import os
kind=os.environ['EX1_INTERFACE']
assert kind in ['cylinder','sphere','embedded']
sphere=kind=='sphere'
embedded=kind=='embedded'
radius=.035 if sphere else .037
half=.025 if embedded else .04
labels=[[f'slide_{i}']+([f'bot_{i}',f'top_{i}'] if embedded else []) for i in ['i','o']]
bcs=['RO' if sphere or embedded else 'RO|IDISC','CY|ODISC']
