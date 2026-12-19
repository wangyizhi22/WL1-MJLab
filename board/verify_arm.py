"""Compare the linked Thumb-2 function in the exact observer ELF to PyTorch."""
import numpy as np
from elftools.elf.elffile import ELFFile
import unicorn as uc
from unicorn.arm_const import *
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
u=uc.Uc(uc.UC_ARCH_ARM,uc.UC_MODE_THUMB|uc.UC_MODE_MCLASS)
u.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M4)
u.mem_map(0x08000000,0x80000)
u.mem_map(0x20000000,0x20000)
with open('WL1-Observer.elf','rb') as f:
    elf=ELFFile(f)
    entry=elf.get_section_by_name('.symtab').get_symbol_by_name('wl1_infer')[0]['st_value']
    for seg in elf.iter_segments():
        if seg['p_type']=='PT_LOAD' and seg['p_filesz']:
            u.mem_write(seg['p_vaddr'],seg.data())
u.reg_write(UC_ARM_REG_C1_C0_2,0xf<<20)
z=np.load('vectors.npz')
err=[]
for i,x in enumerate([*z['x'],*[np.full(12,k,dtype='float32') for k in [np.nan,np.inf,150]]]):
    u.mem_write(0x20010000,x.tobytes())
    u.reg_write(UC_ARM_REG_SP,0x2001fff0)
    u.reg_write(UC_ARM_REG_LR,0x0807f001)
    u.reg_write(UC_ARM_REG_R0,0x20010000)
    u.reg_write(UC_ARM_REG_R1,0x20010100)
    u.emu_start(entry|1,0x0807f000,count=900000)
    assert u.reg_read(UC_ARM_REG_PC)==0x0807f000
    out=np.frombuffer(u.mem_read(0x20010100,16),dtype='float32')
    ok=u.reg_read(UC_ARM_REG_R0)
    if i<len(z['x']):
        assert ok==1 and np.isfinite(out).all()
        err.append(abs(out-z['y'][i]))
    else:assert ok==0 and np.all(out==0)
print('Vectors',len(err),'max abs error per physical output',np.max(err,axis=0))
assert np.max(err)<0.00003
print('PASS, also rejected NaN, infinity, out-of-bounds. Inference only, no peripheral simulation.')
