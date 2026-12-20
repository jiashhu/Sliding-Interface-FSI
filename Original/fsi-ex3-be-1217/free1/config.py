import os
case=os.environ['EX3_CASE']
target={'S1':116738,'S2':120523,'S3':97880,'S4':76413}[case]
radius=.13 if case=='S2' else .12
labels=[['slide_i'],['slide_o']]
sphere=True
half=None
embedded=False
