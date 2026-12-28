import gzip, json
from fractions import Fraction
from math import gcd
from functools import reduce

SYM2Z = {s:i+1 for i,s in enumerate("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu".split())}

def reduced(counts):
    # counts: dict Z->Fraction
    fr = {z: Fraction(c).limit_denominator(10000) for z,c in counts.items() if c}
    den = reduce(lambda a,b: a*b//gcd(a,b), [f.denominator for f in fr.values()], 1)
    ints = {z: int(f*den) for z,f in fr.items()}
    g = reduce(gcd, ints.values())
    return tuple(sorted((z, v//g) for z,v in ints.items()))

import os, sys
# Usage: python extract_eform.py <matbench_mp_e_form.json.gz>
p=sys.argv[1] if len(sys.argv)>1 else "matbench_mp_e_form.json.gz"
with gzip.open(p,'rt') as f:
    d=json.load(f)
print(d["columns"], len(d["data"]))
out=[]
for row in d["data"]:
    struct, eform = row[0], row[1]
    counts={}
    for site in struct["sites"]:
        for sp in site["species"]:
            z=SYM2Z[sp["element"]]
            counts[z]=counts.get(z,0)+sp.get("occu",1)
    out.append({"comp": reduced(counts), "e_form": eform, "natoms": len(struct["sites"])})
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"eform_compositions.json"),"w"))
print("saved", len(out), out[0])
