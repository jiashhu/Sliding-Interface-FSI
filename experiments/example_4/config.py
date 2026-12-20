case=4
inflow=True
kind='cylinder'
sphere=embedded=False
radius,half,outer,mu=(.118,.16,.14,.001)
labels=[['slide_i'],['slide_o']]
bcs=['RO|IZmin','CY|OZmin'] if inflow else ['RO|IDISC','CY|ODISC']
mesh_h, base_radius, blade = (.008,.11,'ship2.msh')
