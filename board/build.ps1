param([string]$Source = (Join-Path $PSScriptRoot '../upstream/car_firmware'))
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$Source=(Resolve-Path $Source).Path
$work="$root\work\observer-firmware"
$build="$root\work\observer-build"
New-Item -ItemType Directory -Force -Path "$root\work\tmp" | Out-Null
$env:TEMP="$root\work\tmp"
$env:TMP=$env:TEMP
robocopy $source $work /E /XJ /R:1 /W:1 /NFL /NDL /NP /NJH
if ($LASTEXITCODE -gt 7) {throw 'Source copy failed'}
$dir="$work\Component\UserApp"
foreach($item in 'infer.c','infer.h','observer.hpp','weights.inc') {
 Copy-Item -LiteralPath "$PSScriptRoot\$item" -Destination $dir -Force
}
$task="$dir\Tasks\MotionControlTask.cpp"
$s=[IO.File]::ReadAllText("$source\Component\UserApp\Tasks\MotionControlTask.cpp")
$anchor='        int left_pwm = static_cast<int>(std::round((even_pwm + difference_pwm)));'
if(!$s.Contains($anchor)){throw 'MotionControlTask.cpp version mismatch'}
$hook=Get-Content "$PSScriptRoot/hook.inc" -Raw
$s=$s.Replace($anchor,$hook+"`n"+$anchor).Replace('#include "BoardHardware.hpp"', '#include "BoardHardware.hpp"'+"`n"+'#include "observer.hpp"')
$s=$s.Replace('        feedback.sample_tick = sample_tick;', "        wl1_shadow.valid=0U;`n        feedback.sample_tick = sample_tick;")
[IO.File]::WriteAllText($task,$s)
Copy-Item -LiteralPath $task -Destination "$PSScriptRoot\MotionControlTask.cpp"
cmake -S $work -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release
if($LASTEXITCODE){throw 'configuration failed'}
cmake --build $build --parallel 6
if($LASTEXITCODE){throw 'cross compile failed'}
Copy-Item "$build\WL1_F411CEU6.elf" "$PSScriptRoot\WL1-Observer.elf"
Copy-Item "$build\WL1_F411CEU6_update.hex" "$PSScriptRoot\WL1-Observer-update.hex"
arm-none-eabi-size "$PSScriptRoot\WL1-Observer.elf"
arm-none-eabi-nm "$PSScriptRoot\WL1-Observer.elf" | Select-String 'wl1_shadow|wl1_infer'
