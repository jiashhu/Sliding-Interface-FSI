import os
case=int(os.environ["PAPER_CASE"])
assert case in (2,4)
inflow=case==4
kind='cylinder'
sphere=embedded=False
radius,half,outer,mu=(.118,.16,.14,.001) if inflow else (.0474,.02,.08,.01)
labels=[['slide_i'],['slide_o']]
bcs=['RO|IZmin','CY|OZmin'] if inflow else ['RO|IDISC','CY|ODISC']
