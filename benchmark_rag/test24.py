"""Rule tests include homonyms, single-token names, boundaries and explicit links."""
import numpy as np
from gate24 import TitleGate
from summary24 import estimate

g=TitleGate(["Terry Flynn\nTerry Flynn was born in London.",
    "London\nA city.", "Sky Inn\nHotel", "New Title\nText",
    "New Title\nOther", "1999\nA year", "A\nA", "Us\nUs"])
assert g.use_old("When did Terry FLYNN leave?")
assert not g.use_old("When did Terry Flynnish leave?")
assert g.use_old("Which London borough?")
assert not g.use_old("Which Londoner?")
assert not g.use_old("Did a 1999 film mention us?")
assert g.variants("When did Terry Flynn leave?",[0,1,2,3,4])==[True,True,True]
assert g.variants("When did Terry Flynn leave?",[0,4,2,3,1])==[True,False,True]
assert g.variants("Sky-Inn and Terry Flynn?",[2,3,0,1,4])==[True,True,True]
assert g.variants("New title?",[3,4,2,0,1])==[True,False,True]
assert g.variants("Sky inn?",[0,4,3,1,5])==[True,False,False]
# Perfect switching with all documents inside the same shared-support component.
x=np.array([[1.,0.,1.,1.],[0.,1.,1.,0.],[0.,1.,1.,0.]])
b,n,l=estimate(x,[5,5,5],123)
assert n==1 and l==3 and np.allclose(b,x.mean(0))
assert np.allclose(b[:,2]-b[:,3]*b[:,0]-(1-b[:,3])*b[:,1],4/9)
print("Gate and paired random-mixture tests passed")
