"""Generate original noisy + improved + gold test datasets. Synthetic, seed-fixed."""
import csv, json, random, re, collections, pathlib
rng = random.Random(42)
OUT = pathlib.Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)

CATS = {
 "fees": ["fees kab jama karni hai last date batao", "my fee receipt is not generated for {month}", "school fees me discount milega kya sibling ke liye", "online payment failed but money deducted for fees", "fee structure for class {cls} please send", "late fee charge kitna lagega", "I paid tuition fee but portal shows pending", "installment me fees de sakte hain kya"],
 "transport": ["bus route {n} late aa rahi hai roz", "my child bus stop change karna hai", "school bus driver phone nahi utha raha", "transport fee alag se kyun liya gaya", "bus me seat nahi milti bacche ko", "pickup time change ho gaya kya aaj", "GPS tracking app me bus nahi dikh rahi", "van wala aaj aaya hi nahi"],
 "attendance": ["mera baccha kal absent tha leave approve karo", "attendance galat mark hui hai present tha wo", "medical leave application class {cls} ke liye", "half day leave chahiye doctor appointment hai", "attendance percentage kitna hai is term", "bina inform kiye absent mark kar diya", "leave form kahan submit karna hai", "sick leave ke liye medical certificate chahiye kya"],
 "exam": ["exam timetable kab aayega class {cls} ka", "result me marks galat aaye hain recheck karo", "admit card download nahi ho raha", "syllabus for final exam please share", "my child missed the test retest hoga kya", "report card kab milega parents meeting me", "exam centre change ho sakta hai kya", "practical exam ki date batao"],
 "admission": ["admission form last date kya hai", "class {cls} me seat available hai kya", "documents kya kya chahiye admission ke liye", "transfer certificate submit karna hai", "admission test kab hoga naye students ka", "age criteria for nursery admission", "online admission form submit nahi ho raha", "waiting list me naam kab aayega"],
 "complaint": ["teacher homework check nahi karte", "classroom me fan kharab hai garmi bahut hai", "canteen ka khana kharab tha kal", "senior students bullying kar rahe hain", "washroom saaf nahi hai complaint hai", "homework bahut zyada diya ja raha hai", "staff ka behaviour rude tha office me", "lost and found me bag mila kya mera"],
}
MONTHS=["April","May","June","July","August","September","October","November"]
def fill(t): return t.format(cls=rng.randint(1,12), n=rng.randint(1,20), month=rng.choice(MONTHS))
def noise(t):
    r=rng.random()
    if r<0.15: t=t.upper()
    elif r<0.3: t=t+" please reply asap!!!"
    elif r<0.45: t="sir/madam "+t
    elif r<0.55: t=t.replace(" ","  ")
    if rng.random()<0.2: t=t+" "+rng.choice(["urgent","pls help","dhanyavaad","thank you","🙏"])
    return t

# original: imbalanced, mislabelled, duplicates
weights={"fees":0.30,"transport":0.22,"attendance":0.18,"exam":0.14,"admission":0.10,"complaint":0.06}
rows=[]
for i in range(420):
    cat=rng.choices(list(weights),weights.values())[0]
    text=noise(fill(rng.choice(CATS[cat])))
    label=cat
    if rng.random()<0.08: label=rng.choice([c for c in CATS if c!=cat])  # mislabel
    rows.append({"id":i+1,"text":text,"label":label,"source":"synthetic_template_noisy"})
# inject duplicates
for j in range(40):
    d=dict(rng.choice(rows)); d["id"]=421+j; rows.append(d)
rng.shuffle(rows)
for i,r in enumerate(rows): r["id"]=i+1

KEYWORDS={"fees":["fee","fees","payment","receipt","installment","discount"],"transport":["bus","transport","van","pickup","gps","driver"],"attendance":["absent","leave","attendance","present","medical"],"exam":["exam","result","admit card","syllabus","test","report card","marks"],"admission":["admission","seat","transfer certificate","waiting list","documents","nursery"],"complaint":["complaint","bullying","kharab","rude","canteen","washroom","fan","homework"]}
def audit_label(text):
    t=text.lower(); scores={c:sum(k in t for k in ks) for c,ks in KEYWORDS.items()}
    best=max(scores,key=scores.get)
    return best if scores[best]>0 else None
def clean(t):
    t=re.sub(r"\s+"," ",t).strip().lower()
    t=re.sub(r"(!{2,})","!",t)
    return t

seen=set(); improved=[]
for r in rows:
    ct=clean(r["text"])
    if ct in seen: continue
    seen.add(ct)
    audited=audit_label(ct) or r["label"]
    improved.append({"id":len(improved)+1,"text":ct,"label":audited,"label_corrected":audited!=r["label"],"quality_flags":"cleaned;deduped"+(";label_audited" if audited!=r["label"] else ""),"source":"improved_from_original"})
# balance: cap each class at median-ish cap 70, keep all minority
by=collections.defaultdict(list)
for r in improved: by[r["label"]].append(r)
cap=40; balanced=[]
for c,rs in by.items(): balanced.extend(rs[:cap])
# augment minority classes to cap with new phrasings (labelled honestly)
AUG={
 "transport":["bus stop par baccha khada hai bus nahi aayi","route change ki jaankari chahiye transport office se","driver sahab tez chalate hain complaint transport me","subah ki bus ka time kya hai kal se"],
 "admission":["naya admission lena hai form kahan milega","seat khali ho to admission confirm kijiye","documents ki list bhej dijiye admission ke liye","transfer certificate jama kar diya admission ke liye"],
 "complaint":["teacher class me dhyaan nahi dete complaint hai","canteen me safai nahi hai khana kharab milta hai","senior bacche chhote baccho ko tang karte hain","office staff sunta nahi hai complaint darj kijiye"],
}
# paraphrase-augment every class: prefix/suffix variants of cleaned rows, labelled
base=list(balanced)
for r in base:
    for pre,suf in [("please batao ",""),(""," jald reply karo")]:
        balanced.append({"id":0,"text":(pre+r["text"]+suf).strip(),"label":r["label"],"label_corrected":False,"quality_flags":"augmented_paraphrase","source":"augmented_paraphrase"})
counts=collections.Counter(r["label"] for r in balanced)
for c,temps in AUG.items():
    i=0
    while counts[c]<max(counts.values()):
        t=temps[i%len(temps)]+f" class {1+i%12}"
        balanced.append({"id":0,"text":t,"label":c,"label_corrected":False,"quality_flags":"augmented_paraphrase","source":"augmented_to_balance"})
        counts[c]+=1; i+=1
rng.shuffle(balanced)
for i,r in enumerate(balanced): r["id"]=i+1

# gold held-out: unseen paraphrase templates, balanced
GOLD_TEMPLATES={
 "fees":["paisa jama karne ki aakhri tareekh kya hai","meri payment receipt abhi tak nahi mili","bhai behen dono padhte hain kuch chhoot milegi","bank se paise kat gaye par school ko nahi mile"],
 "transport":["bacche ko lene wali gaadi roz der se aati hai","hamara stop badal dijiye naye ghar ke paas","chalak sahab phone nahi uthate","gaadi me bheed bahut hoti hai seat nahi milti"],
 "attendance":["kal baccha bimar tha chhutti manzoor kijiye","galti se gerhaazir laga diya jabki wo aaya tha","aadhe din ki chhutti chahiye doctor ke paas jana hai","is term me haaziri kitne percent hai"],
 "exam":["pariksha ki samay sarini kab aayegi","number kam aaye hain dobara jaanch kijiye","pravesh patra download nahi ho raha","pathyakram bhej dijiye antim pariksha ka"],
 "admission":["dakhila lene ki aakhri tareekh bataiye","kya is kaksha me jagah khali hai","dakhile ke liye kaun se kagaz lagenge","prateeksha soochi me hamara naam kab aayega"],
 "complaint":["adhyapak grih karya jaanch nahi karte","kaksha ka pankha band hai bahut garmi hai","bade bacche pareshan karte hain","shauchalay ganda hai safai nahi hoti"],
}
gold=[]
for cat,temps in GOLD_TEMPLATES.items():
    for k in range(25):
        gold.append({"id":len(gold)+1,"text":temps[k%len(temps)],"label":cat,"source":"synthetic_gold_paraphrase_heldout"})

def write(name,data):
    with open(OUT/name,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
    print(name,len(data),collections.Counter(r["label"] for r in data))
write("original.csv",rows); write("improved.csv",balanced); write("gold_test.csv",gold)
json.dump({"original":len(rows),"improved":len(balanced),"gold":len(gold)},open(OUT/"sizes.json","w"))
