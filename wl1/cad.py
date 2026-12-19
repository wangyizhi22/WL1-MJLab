import gmsh as g, numpy as np
g.initialize()
g.option.setNumber('General.Terminal',0)
for i in range(1,9):
    g.clear()
    m=g.model
    m.occ.importShapes(f'CAD/{i:02}.step')
    m.occ.synchronize()
    bb=np.array(m.getBoundingBox(-1,-1))
    print(i,bb.round(3), (bb[3:]-bb[:3]).round(3),[(round(m.occ.getMass(*v)),np.round(m.occ.getCenterOfMass(*v),1).tolist()) for v in m.getEntities(3)])
    cy=[]
    for ent in m.getEntities(2):
        if m.getType(*ent) in ['Cylinder','Cylindrical surface']:
            a=np.array(m.getBoundingBox(*ent))
            cy.append(((a[:3]+a[3:])/2).round(2).tolist()+ (a[3:]-a[:3]).round(2).tolist())
    print(len(cy),cy[:18])
    g.option.setNumber("Mesh.MeshSizeMax",3.0)
    g.option.setNumber("Mesh.MeshSizeFromCurvature",18)
    g.option.setNumber('Mesh.Binary',1)
    m.mesh.generate(2)
    g.write(f'CAD/{i:02}.stl')
g.finalize()
