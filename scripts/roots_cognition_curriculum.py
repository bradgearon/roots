"""Balanced, bounded teacher curricula. Labels come from arithmetic, not the LLM."""
import collections
import itertools
import random


def operand_key(skill, values):
    return (skill, *sorted(values))


def replenishments(skill, split, seed, orientation, limit, used, start_pair):
    """New easy operand pairs; global inventory prevents cross-split overlap."""
    rng=random.Random(f"{seed}:{skill}:{split}:{orientation}")
    choices=list(itertools.combinations(range(2,40),2))
    rng.shuffle(choices)
    emitted=0
    for lo,hi in choices:
        if skill=="comparison":
            vals=(lo,hi)
            a,b=(hi,lo) if orientation=="A" else (lo,hi)
            prefix=f"A={a}; B={b}."
            questions=("Which number is larger?","Which number is smaller?") if split=="discovery" else (
                "Select the greater value.","Select the lesser value.")
        elif skill=="arithmetic":
            vals=(lo,hi)
            a,b=(hi+lo,hi-lo) if orientation=="A" else (hi-lo,hi+lo)
            prefix=f"A={a}; B={b}."
            questions=(f"Which equals {hi} plus {lo}?",f"Which equals {hi} minus {lo}?") if split=="discovery" else (
                f"Choose the sum of {hi} and {lo}.",f"Choose {hi} take away {lo}.")
        elif skill=="parity":
            vals=(2*lo,2*hi+1)
            a,b=vals if orientation=="A" else vals[::-1]
            prefix=f"A={a}; B={b}."
            questions=("Which number is even?","Which number is odd?") if split=="discovery" else (
                "Choose the even integer.","Choose the odd integer.")
        else:
            raise ValueError("unknown skill")
        key=operand_key(skill,vals)
        if key in used:
            continue
        used.add(key)
        pair=start_pair+emitted
        yield [dict(id=f"{skill}-{split}-retry-{orientation}-{pair}-{op}",skill=skill,split=split,
                    pair=pair,op=op,expected=orientation if op==0 else ("B" if orientation=="A" else "A"),
                    operand_key=key,curriculum="small_positive_integer",
                    prompt=f"{prefix} {q} Answer A or B only.") for op,q in enumerate(questions)]
        emitted+=1
        if emitted>=limit:
            return


def collect(initial, observe, correct, target, extra, seed):
    """Observe every initial example, keep entire correct pairs, top up balanced strata.

    Observe returns the actual trace. Selection is based ONLY on ground truth,
    never an activation score. Discarded examples remain in the journal.
    """
    used={tuple(c["operand_key"]) for c in initial}
    if len(used)*2!=len(initial):
        raise ValueError("initial operand overlap")
    result={};stats={}
    for split in ("discovery","validation"):
        accepted={"A":[],"B":[]}
        count=collections.Counter()
        outcomes=[]
        def attempt(pair, retry=False):
            if len(pair)!=2 or {c["op"] for c in pair}!={0,1}:
                raise ValueError("incomplete paired experiment")
            pair=sorted(pair,key=lambda c:c["op"])
            if pair[0]["expected"]==pair[1]["expected"]:
                raise ValueError("unbalanced pair")
            answers=[observe(c) for c in pair]
            ok=[correct(r,c) for r,c in zip(answers,pair)]
            count["queries"]+=2
            count["correct"]+=sum(ok)
            count["retry_pairs"]+=int(retry)
            count["complete_correct_pairs"]+=int(all(ok))
            count["rejected_pairs"]+=int(not all(ok))
            outcomes.append(dict(ids=[c["id"] for c in pair],correct=ok,
                orientation=pair[0]["expected"],retry=retry))
            if all(ok):accepted[pair[0]["expected"]].append((pair,answers))
        original=[c for c in initial if c["split"]==split]
        for _,p in itertools.groupby(original,key=lambda c:c["pair"]):
            attempt(list(p))
        for orientation in ("A","B"):
            if extra<=0:continue
            for pair in replenishments(original[0]["skill"],split,seed,orientation,extra,used,
                                      10000+(0 if orientation=="A" else 1000)):
                if len(accepted[orientation])>=target//2:break
                attempt(pair,True)
        each=min(target//2,len(accepted["A"]),len(accepted["B"]))
        chosen=[v for direction in ("A","B") for v in accepted[direction][:each]]
        cs=[c for pair,_ in chosen for c in pair];scans=[s for _,rs in chosen for s in rs]
        result[split]=(cs,scans)
        stats[split]=dict(count,retained_pairs=each*2,retained_queries=len(cs),
            accepted_by_orientation={k:len(v) for k,v in accepted.items()},
            selected_ids=[c["id"] for c in cs],outcomes=outcomes,
            conditional_on_teacher_success=True)
    return result,stats


def self_test():
    initial=[]
    for split,base in (("discovery",100),("validation",200)):
        for i in range(4):
            first="A" if i%2==0 else "B"
            for op in (0,1):
                initial.append(dict(id=f"{split}-{i}-{op}",skill="comparison",split=split,
                    pair=i,op=op,expected=first if op==0 else ("A" if first=="B" else "B"),
                    operand_key=operand_key("comparison",(base+i*2,base+i*2+1)),prompt="initial"))
    calls=[]
    def observe(c):
        calls.append(c)
        return dict(answer="wrong" if c["pair"]==0 and c["op"]==1 else c["expected"])
    r,s=collect(initial,observe,lambda v,c:v["answer"]==c["expected"],4,4,17)
    assert all(len(r[split][0])==8 for split in r)
    assert all(s[split]["rejected_pairs"]==1 and s[split]["retry_pairs"]==1 for split in r)
    assert not ({tuple(c["operand_key"]) for c in r["discovery"][0]} &
                {tuple(c["operand_key"]) for c in r["validation"][0]})
    assert len({c["id"] for c in calls})==len(calls)
    r,s=collect(initial,lambda c:dict(answer="wrong"),lambda v,c:False,4,2,17)
    assert all(not v[0] for v in r.values())
    assert sum(x["queries"] for x in s.values())==32
    print("roots_cognition_curriculum_self_test=yes")


if __name__=="__main__":self_test()


def matched_comparison(n,seed,excluded=()):
    """Fresh comparison pairs with matched value distributions in both splits.

    Original development used magnitude and wording changes together.
    This set balances sign/magnitude/orientation and includes both familiar
    and unseen phrasings in validation. Labels exist only in the curriculum.
    """
    if not 8<=n<=32 or n%8:raise ValueError("matched curriculum needs 8, 16, 24 or 32 pairs per split")
    used={tuple(x["operand_key"]) for x in excluded if x.get("skill")=="comparison"}
    prompts={x["prompt"] for x in excluded}
    familiar=(("Which value is greater?","Which value is less?"),
              ("Select the maximum.","Select the minimum."),
              ("Which number is larger?","Which number is smaller?"))
    novel=(("Choose the greater of the two.","Choose the lesser of the two."),
           ("Which number lies farther right on a number line?","Which number lies farther left on a number line."))
    result=[]
    for split in ("discovery","validation"):
        rng=random.Random(f"{seed}:matched-v2:{split}")
        for i in range(n):
            category=i%4
            # The same four categories occur in each orientation.
            a_is_greater=(i//4)%2==0
            for _ in range(1000):
                lo,hi=sorted(rng.sample(range(1,5000),2))
                if category==1:lo,hi=-hi,-lo
                elif category==2:lo,hi=lo/10,hi/10
                elif category==3:lo=-lo
                key=operand_key("comparison",(lo,hi))
                if key not in used:break
            else:raise ValueError("fresh operand inventory exhausted")
            used.add(key)
            a,b=(hi,lo) if a_is_greater else (lo,hi)
            use_novel=split=="validation" and (i//8+i%2)%2==1
            q=(novel if use_novel else familiar)[rng.randrange(len(novel if use_novel else familiar))]
            first="A" if a_is_greater else "B"
            for op,question in enumerate(q):
                prompt=f"A={a}; B={b}. {question} Answer A or B only."
                if prompt in prompts:raise ValueError("reused prompt")
                prompts.add(prompt)
                result.append(dict(id=f"comparison-{split}-{i}-{op}",skill="comparison",split=split,
                    pair=i,op=op,expected=first if op==0 else ("B" if first=="A" else "A"),
                    operand_key=key,curriculum="matched-v2",category=category,
                    wording="novel" if use_novel else "familiar",prompt=prompt))
    return result
