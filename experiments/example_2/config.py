case=2
inflow=False
kind='cylinder'
sphere=embedded=False
radius,half,outer,mu=(.0474,.02,.08,.01)
labels=[['slide_i'],['slide_o']]
bcs=['RO|IZmin','CY|OZmin'] if inflow else ['RO|IDISC','CY|ODISC']
mesh_h, base_radius, blade = (.0024,.045,'RO1.msh')
