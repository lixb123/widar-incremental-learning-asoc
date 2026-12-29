"""Rebuild the supplementary tables from CSVs and check them against per-person outcomes."""
from pathlib import Path
import argparse
import json
import hashlib
import textwrap
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--results',type=Path,default=HERE.parents[1]/'results')
args=p.parse_args()
D=args.results
def read(s):
    return pd.read_csv(D/(s+'.csv'))
a=read('summary')
e=read('additional')
b=read('b_summary')
fold=read('b_fold')
mode=read('b_mode')
room=read('b_room_user')
people=read('b_all_room_user')
order=read('b_order')
budget=read('b_budget')
meta=json.loads((HERE/'source_counts.json').read_text())
assert (len(a),len(e),len(b))==(16,13,36)
assert list(a.model)==list(b.model[:16])
assert all((d.n==9216).all() and (d.endpoints==4608).all() and (d.obs==5253120).all() for d in (a,e,b))
assert (fold.n==3072).all() and (mode.n==2304).all() and (room.n==1152).all()

def compare(series, values):
    np.testing.assert_allclose(np.asarray(series),values,atol=2e-7,rtol=0)
def risk_check(r, drops, losses):
    compare(r.drops, drops.sum(axis=0))
    compare(r.loss, losses.mean(axis=0))
    k=(len(losses)+9)//10
    compare(r['tail'], np.sort(losses,axis=0)[-k:].mean(axis=0))
def check(source,tab,seed0):
    z=np.load(D/(source+'.npz'))
    names=z['methods' if 'methods' in z else 'arms'].tolist()
    assert names==list(tab.model)
    y=z['rows']
    assert len(y)==(23040 if source=='extra' else 30720)*len(names)
    x=y[y[:,0]==24].reshape(4608,5,len(names),19)
    assert np.array_equal(np.unique(x[:,:,:,1]),seed0+101*np.arange(48))
    assert np.all(x[:,:,:,8]==np.arange(len(names)))
    assert np.all(x[:,:,:,6]==np.array([1,1,1,2,3])[None,:,None])
    head=x[:,0,0]
    early=np.where(head[:,5]==23,3,4)
    late=7-early
    ix=np.arange(len(early))
    src=x[:,:3].mean(1)
    first=x[ix,early]
    last=x[ix,late]
    fi=(src[:,:,11]+first[:,:,11]+last[:,:,11])/3
    ac=(src[:,:,14]+first[:,:,14]+last[:,:,14])/3
    bw=((src[:,:,11]-src[:,:,9])+(first[:,:,11]-first[:,:,10]))/2
    af=(np.maximum(0,src[:,:,9:11].max(-1)-src[:,:,11])+np.maximum(0,first[:,:,10]-first[:,:,11]))/2
    dif=np.stack((first[:,:,10]-first[:,:,9],last[:,:,11]-last[:,:,10]),1)
    lo=np.maximum(0,-dif)
    drops=dif< -1e-9
    for key,vals in [('F1',fi),('Acc',ac),('AF',af),('BWT',bw),('post',(first[:,:,10]+last[:,:,11])/2)]:
        compare(tab[key],vals.mean(0))
    compare(tab.fix,(first[:,:,15]+last[:,:,16]).sum(0))
    compare(tab.harm,(first[:,:,17]+last[:,:,18]).sum(0))
    risk_check(tab,drops.reshape(-1,len(names)),lo.reshape(-1,len(names)))
    if source=='second_metrics':
        for field,col,by in [('fold',2,fold),('mode',3,mode),('order',5,order)]:
            for j,r in by.groupby(field):
                mask=head[:,col]==j
                t=r.set_index('model').loc[names]
                for metric,values in [('F1',fi),('Acc',ac),('BWT',bw),('AF',af)]:
                    compare(t[metric],values[mask].mean(0))
                risk_check(t,drops[mask].reshape(-1,len(names)),lo[mask].reshape(-1,len(names)))
        for (d,u),r in room.groupby(['room','user']):
            sel=x[:,d+1,0,7]==u
            s=x[sel,d+1]
            stage=np.where(head[sel,5]//10==d,1,2)
            v=np.arange(len(s))
            after=s[v,:,9+stage]
            before=s[v,:,8+stage]
            t=r.set_index('model').loc[names]
            compare(t['post'],after.mean(0))
            compare(t['start'],before.mean(0))
            risk_check(t,after-before< -1e-9,np.maximum(0,before-after))
        for (d,u),r in people.groupby(['room','user']):
            sel=(x[:,:,0,6]==d)&(x[:,:,0,7]==u)
            t=r.set_index('model').loc[names]
            compare(t[['f0','f1','f2','a0','a1','a2']],x[sel][:,:,9:15].mean(0))
    print(source,len(y),'rows independently checked')
    if 'rotations' in z:
        w=z['rotations']
        return w[w[:,0]==24,-2:]

fa=check('metrics',a,51001)
check('extra',e,51001)
fb=check('second_metrics',b,61001)
assert fa.shape==fb.shape==(1152,2)
assert (fa==1).sum()==2300
s=[]
def put(x=''):
    s.append(x.strip('\n'))
def text(x):
    for p in x.strip().split('\n\n'):
        put(textwrap.fill(' '.join(p.split()),width=94,break_long_words=False,break_on_hyphens=False))
        put()
def title(x):
    if s:put(r'\clearpage')
    put(r'\section*{'+x+'}')
def sub(x):
    put(r'\subsection*{'+x+'}')
def no(x):
    return str(int(x))
def fmt(x,n=3):
    return f'{x:.{n}f}'
def div():
    return r'\midrule'
N=0
def table(title,spec,header,rows,size='small',gap='3.2',stretch='1.10'):
    global N
    N+=1
    put(r'\par\begingroup')
    put('\\'+size+r'\setlength{\tabcolsep}{'+gap+r'pt}\renewcommand{\arraystretch}{'+stretch+'}')
    put(r'\noindent\textbf{Table S'+str(N)+r'.}')
    put('  '+title)
    put(r'  \par\nobreak\smallskip')
    put(r'\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+spec+r'@{}}')
    put(r'\toprule')
    for row in header:
        put('  '+row+r' \\')
    put(div())
    for row in rows:
        if isinstance(row,str):put(row)
        else:put('  '+' & '.join(map(str,row))+r' \\')
    put(r'\bottomrule')
    put(r'\end{tabular*}\par\endgroup\medskip')
def scores(tbl,caption,groups=()):
    rows=[]
    for j,q in enumerate(tbl.itertuples()):
        if j in groups:rows.append(div())
        rows.append([q.model]+[fmt(v,4) for v in (q.F1,q.Acc,q.AF,q.BWT)]+[no(q.drops),fmt(q.loss,4),fmt(q.tail,4),no(q.fix),no(q.harm)])
    table(caption,'l'+'r'*9,[r'Key & F1 & Acc. & AF & BWT & Drops & Mean & Tail & Fix & Harm'],rows,'small','2.3','1.19')

put(r"""
\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=20mm,top=19mm,bottom=19mm,headheight=13pt]{geometry}
\usepackage{amsmath,booktabs,mathptmx,fancyhdr,microtype}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\textit{Incremental Wi-Fi gesture recognition}}
\fancyhead[R]{\small Supplementary material}
\fancyfoot[C]{S\thepage}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt plus 1pt}
\raggedbottom
\begin{document}
\begin{center}
  {\LARGE\bfseries Supplementary material}\\[5pt]
  {\large Participant isolation, incremental learning controls and stagewise results}
\end{center}
\section*{S1\quad Data and evaluation protocol}
""")
text(r"""We evaluate the same six gestures throughout two room updates. The first experiment compares
candidate decision rules and identifies the contribution of source calibration.
The second experiment tests a separately specified residual update on fresh draws from
the same recordings. We report the experiments separately throughout.""")
sub('S1.1\\quad Recording units and class mapping')
text(r"""A Widar3.0 trial groups six receiver traces recorded for one participant, gesture, body location,
facing orientation and repetition in a room. The nominal grid contains 17 participant--room
combinations, six gestures and five levels each of location, orientation and repetition.
Quality checks excluded 20 of 12,750 trials. Twelve lacked sufficient usable
three-antenna records, seven fell outside the duration window and one had a truncated packet.
The retained 12,730 trials cover 16 participants. U3 contributed trials to both target rooms.""")
rows=[]
for r,v in meta['rooms'].items():
    rows.append([r,', '.join(map(str,v['users'])),*v['labels'],v['n']])
rows.extend([div(),['All','16 people',*np.sum([v['labels'] for v in meta['rooms'].values()],axis=0),12730]])
table('Retained trial counts by room and canonical gesture.','llrrrrrrr',
      ['Room & Participants & 1 & 2 & 3 & 4 & 5 & 6 & Total'],rows)
text(r"""Labels 1--6 denote push and pull, sweep, clap, slide, horizontal draw-O and horizontal
draw-zigzag, respectively. All dates below refer to 2018. Room 1 uses November 30 and Room 3
uses December 11. In Room 2, U1 and U6 were recorded on December 4 and 9, respectively.
For U2, December 8 labels 1--4 retain their numbering and December 5 labels 1--2 become
5--6. For U3, December 8 labels 1--3 retain their numbering and December 5 labels 1--3
become 4--6. Thus the room comparison includes variation in people and recording days.""")
sub('S1.2\\quad Source training and participant exclusion')
rows=[]
for f,v in meta['folds'].items():
    rows.append([f,*[', '.join(map(str,v[h])) for h in ('train','validation','test')],
                 ' / '.join(map(str,v['counts'])),str(v['encoder'])+' / '+str(v['graph'])])
table('Room 1 partitions. Counts follow the three participant columns.','llllrr',
      ['Fold & Training & Validation & Test & Six-class counts & Epochs'],rows)
text(r"""The source study used nine Room 1 gestures, with 10,115 valid trials before partitioning.
The last column gives the validation-selected encoder and graph epochs. We retained the
first six output classes for transfer. Each fold has its own frozen source representation
and validation calibration. Each update changes only the linear head in the learning methods.

We used the three source test participants and rotated one query participant in each target
room. Both target identities were excluded from both demonstration pools and from replay.
This rule also excludes U3 in both rooms whenever U3 is a query participant in either.
The two target rooms contribute eight participant--room combinations and seven distinct people.
Every target update uses two demonstrators and ten labeled trials per class per demonstrator.
Each of the two arrival orders uses the same demonstrations and queries.

Each recorded link yields 32 time frames of 38 Doppler bins after interpolation on a 200 Hz grid. The encoder represents each link by 64 features. The graph classifier uses all six receivers and six additional views, each omitting one receiver. The full queries contain 120 trials per class. The skewed subset assigns counts of
120, 96, 78, 60, 42 and 24 to a random permutation of the six classes. We score each
query set both as a single batch and in disjoint groups of 60. Only the evaluation
sampler and scorer use query labels. The classifier and neighborhood calculations
operate on the observations in each unlabeled batch.""")

title(r'S2\quad Development experiment and diagnostic controls')
text(r"""We first compared a calibrated gate, a search over groups of class changes and a
discrete step rule. We fixed this initial comparison before drawing the 48 seed values
$51001+101i$ with $i=0,\ldots,47$. The diagnostic controls in Section S2.2 reuse those draws.
The main experiment in Section S3 uses a different seed list.""")
sub(r'S2.1\quad Original comparison')
scores(a,'Development results with 24 replay items. Section S4 defines all columns.',(9,))
text(r"""FT fine-tunes on the new demonstrations. ER adds the mean replay cross-entropy.
DER++ adds half the replay cross-entropy and half the mean squared logit error.
Half takes half the resulting parameter displacement at each stage. LwF distills
the previous head on the current demonstrations at temperature 2. EWC applies a
diagonal penalty of strength 1,000 using accumulated squared score gradients.
Joint refits from the source head on all available training domains, giving each
domain equal total weight. Confidence accepts the current DER++ class when its
maximum softmax probability exceeds that of the preceding head.
Frozen keeps the source classifier unchanged.

The fitting step uses 32 full-batch Adam iterations at learning rate 0.001,
with moments 0.9 and 0.999 and numerical constant $10^{-8}$. At the first
update the 24 replay examples come from Room 1, four per class. At the second
update each class contributes two source and two first-target examples.
Replay logits refer to the model at storage time. Methods without replay
do not consume the buffer. Joint retains the full training history.""")
sub(r'What the three development switches changed')
text(r"""\textbf{A} tests whether the proposed class exceeds the previous class by more than 0.02
under a mixture of 80\% calibrated source probabilities and 20\% updated probabilities.
\textbf{B} compares changes jointly by their old and proposed class labels. It can
exclude one or two active directions or retain the previous decisions. Without A,
B uses the mean of the temperature-scaled source and updated probabilities.
\textbf{C} chooses a multiple in $\{0,0.25,0.50,0.75,1\}$ of the DER++ parameter step.
Its score subtracts any increase in replay loss and 0.1 times the mean squared
replay-logit change from the decrease in demonstration loss.

ABC improved terminal F1 over DER++ by 0.1244 percentage points and reduced the
number of declining updates from 2,934 to 641. C took the full step in 2,300 of
2,304 fitted updates. The near-equality of AB and ABC therefore prompted a
separate examination of the information entering the gate.""")
title(r'S2.2\quad What source calibration explains')
text(r"""The first comparison changed both how evidence was combined and whether a decision
could change. The controls in Table S4 apply alternative rules to the stored classifiers
on the same examples. The ABC row reproduces the original comparison.
The other rows examine the source predictor, the gate and the update used to
generate candidate labels.""")
scores(e,'Diagnostic controls on the first 48 draws. ABC is the repeated control.',(3,7))
sub('Separating source evidence from parameter updates')
text(r"""Static predicts from source calibration at all three stages. Direct takes the
argmax of the 80:20 probability mixture, using the initial head at stage zero and
the C head after each update. StaticGate begins with the uncalibrated source
decision and can switch to the fixed calibrated prediction when the probability
margin exceeds 0.02. This difference in starting predictions accounts for the
nonzero update counts under StaticGate.

A full source calibration uses eight shared coefficients per class score.
Four multiply the full-view logit, the mean logit over seven views, the
standard deviation of view probabilities and their mean. The remaining four
multiply neighbor probabilities and their logarithms in two embedding spaces.
The full-view and mean logits are divided by two, probabilities use temperature 1.6,
and the logarithm has offset 0.005. Each neighborhood contains the 12 nearest
other trials by cosine similarity. The averaging weights use a softmax with
similarities multiplied by 14. The coefficient fit minimizes source validation
cross-entropy plus 0.001 times the squared coefficient norm.

LocalA and LocalABC refit the four coefficients that use only the current
observation. One allows at most one direction to be excluded by B. The six
methods ending in gate or Gate below ABC retain A and B and replace the
candidate head with the named update. Each rule uses the same two arrival
orders. Static exceeded ABC by 0.4251 F1 points, and Direct added 0.0360
points over Static. The next experiment therefore takes the calibrated
source as the starting point for residual updates.""")
title(r'S3\quad Main experiment on a second set of draws')
text(r"""We specified the second comparison after the diagnostic controls. This experiment
uses 48 seed values $61001+101i$, $i=0,\ldots,47$. Each row uses 4,608 terminal
scores and 9,216 target updates. Section S3.1 maps the keys to the inference rules.""")
scores(b,'Main results for all 36 configurations. The full method has key All.',(9,16,18,26,30))
text(r"""All improved terminal F1 by 0.1839 points over Static, 0.1387 over Direct and
0.1279 over Transport. Relative to Transport, All reduced declining updates by
1,318. Direct produced 499 fewer declines than All. UpdatedViews gave the highest
terminal F1, while All recorded 782 fewer declines than UpdatedViews. Static and
FrozenBlend make the same decisions at all stages.""")
title(r'S3.1\quad Method keys and controlled comparisons')
text(r"""The first 16 keys in Table S5 retain their definitions from Section S2.1.
The next 20 keys separate source calibration from residual updates, selective
decisions and recalculation of the view statistics. The static score vector
$c$ comes from source validation. The source linear head is $W_0$, the updated
head is $W_t$ and the full-view representation with intercept is $x$.
The residual is $d=x(W_t-W_0)$. The base prediction uses $c+d$.""")
rows=[
['Static','Fixed source calibration','Unchanged calibrated scores at every stage'],
['Direct','Direct decision','Probability mixture using the current DER++ head'],
['Transport','Base residual','Calibrated scores plus the DER++ residual'],
['Smooth','S','Residual smoothed over both neighborhoods'],
['Guard','G','Guarded decisions on the base residual'],
['SmoothGuard','S+G','Smoothed residual with the guard'],
['Trust','T','Residual from a bounded head displacement'],
['SmoothTrust','S+T','Smoothed residual from the bounded head'],
['GuardTrust','G+T','Guard applied to the bounded residual'],
['All','S+G+T (full)','All three operations'],
['Blend','Alternative start','Direct after stage zero, with a Static start'],
['OneFlow','One exclusion','Full rule with at most one direction excluded'],
['Point','Pointwise margin','Full rule without the directional search'],
['FrozenBlend','Fixed mixture','Direct at stage zero, held fixed throughout'],
['UpdatedViews','DER++ views','Recompute the eight statistics with DER++'],
['PointViews','Guarded views','TrustViews with only the pointwise margin'],
['HalfViews','Half views','Recompute the statistics with Half'],
['TrustViews','Bounded views','Recompute the statistics with the bounded head'],
['ERviews','ER views','Recompute the statistics with ER'],
['LwFviews','LwF views','Recompute the statistics with LwF']]
assert [x[0] for x in rows]==list(b.model[16:])
table('Mapping of the additional main-experiment keys.','lll',
      ['Original key & Description & Decision rule'],rows,'small','3.0','1.13')
text(r"""\textbf{T} first proposes a DER++ step from the last committed head. It limits
the root mean square of the class-centered replay-logit displacement to 0.10.
The median fractions retained were 0.669 and 0.603 at the first and second stages.
\textbf{S} gives the trial half the weight and each neighborhood one quarter,
using the flattened receiver embeddings and the normalized fused representation.

\textbf{G} uses $0.8\,\mathrm{softmax}(c+d)+0.2\,\mathrm{softmax}(c)$,
with the smoothed residual when S is active. A proposed class must exceed the
previous class by more than 0.02. Among eligible changes, G compares the full
set with exclusions of one or two active directions. It averages soft-count
macro-F1 and accuracy with equal weights and retains the previous decisions
unless the best score improves by more than $10^{-6}$.

The Direct control in this experiment uses the unscaled DER++ step. The first
experiment's Direct diagnostic used the C step. Both mix 80\% calibrated source
probability and 20\% temperature-scaled head probability. Blend and Direct
have identical terminal scores but different starting decisions. This accounts
for the difference in their decline counts.""")

def grouped(data,field,labels,per,caption):
    out=[]
    for j,key in enumerate(b.model):
        if j in (9,16,18,26,30):out.append(div())
        row=[key]
        v=data[data.model==key].set_index(field)
        for h in labels:
            for metric,decimal in per:
                value=v.at[h,metric]
                row.append(no(value) if decimal==0 else fmt(value,decimal))
        out.append(row)
    n=len(per)
    heads=[' & '+' & '.join(r'\multicolumn{'+str(n)+'}{c}{'+v+'}' for v in labels.values()),
           'Key & '+' & '.join([{'drops':'N','loss':'Loss','Acc':'Acc.','post':'Post'}.get(k,k) for k,_ in per]*len(labels))]
    table(caption,'l'+'r'*n*len(labels),heads,out,'small','1.5','1.18')

title(r'S3.2\quad Variation across source partitions')
text(r"""Each fold contributes 1,536 terminal scores and 3,072 target updates per method.
F1 and accuracy are terminal percentages averaged over the three rooms.
N counts target updates with lower personal macro-F1. Loss is the mean nonnegative
decrease in percentage points across all target updates in that fold.""")
grouped(fold,'fold',{1:'Fold 1',2:'Fold 2',3:'Fold 3'},
        [('F1',2),('Acc',2),('drops',0),('loss',3)],'Main results by source fold.')
text(r"""The third fold has the lowest three-room terminal F1. For All, Room 1 ends at
77.995 in this fold, compared with 94.349 and 94.682 in the other two.
Its first and second target rooms end at 95.579 and 95.583. The source result
includes U17, whose terminal F1 is 40.232. The largest number of target declines
for All occurs in Fold 1, with 937 events.""")
title(r'S3.3\quad Query size and class distribution')
text(r"""Balanced and skewed refer to the class distribution of the held-out queries.
Each condition contributes 1,152 terminal scores and 2,304 target updates per
method. Full uses one batch per person and room. A batch size of 60 partitions
the same records into 12 balanced-set batches or seven skewed-set batches.
The class composition of each individual batch can vary.""")
grouped(mode,'mode',{0:'Balanced full',1:'Balanced 60',2:'Skewed full',3:'Skewed 60'},
        [('F1',2),('drops',0),('loss',3)],'Terminal F1, number of declines (N) and mean loss by query condition.')
text(r"""For All, the difference between full and 60-trial terminal F1 is 1.140 points
on balanced queries and 1.248 points on skewed queries. DER++ and the other
direct linear heads give the same predictions under either partition of a fixed
query set. The neighborhood calculations use the observations available within
each batch.""")
for r,users,blurb in [
    (2,[1,2,3,6],r"""U2 gains 0.412 points on average under All, from 94.021 to 94.433.
    Of 1,152 updates, 149 reduce F1. U6 starts at 99.354, gains 0.016 points
    and records 66 declines. U3 contributes separate observations in Rooms 2 and 3.
    The exclusion rule always follows the participant across rooms."""),
    (3,[3,7,8,9],r"""For U8, All raises mean F1 from 90.604 to 90.654 and records 444
    declines. The highest tenth of losses averages 0.941 points. U7 improves from
    93.112 to 93.335, with 231 declines and an upper-tail mean of 0.332.
    Averaging by participant before comparing rooms preserves these differences.""")]:
    title(r'S3.'+str(2+r)+r'\quad Room '+str(r)+' participants at arrival')
    text(r"""Each participant contributes 1,152 arrival events per method. Post is the
    participant's mean macro-F1 immediately after that room's update. N counts
    declines from the preceding stage. Loss averages the nonnegative decreases
    over all 1,152 events. The post-update score for the first target precedes
    the final update, so it can differ from the terminal score.""")
    grouped(room[room.room==r],'user',{u:'U'+str(u) for u in users},
            [('post',2),('drops',0),('loss',3)],'Personal macro-F1 and decline measures for Room '+str(r)+'.')
    text(blurb)

title(r'S3.6\quad Personal trajectories, order and memory')
text(r"""The three columns for each metric track the source model and both subsequent
updates in chronological order. We average over the two arrival orders, so the
middle column mixes results before and after the participant's own room arrived.
Tables S9 and S10 instead center the comparison on the arrival of that room.""")
rows=[]
for j,v in enumerate(people[people.model=='All'].sort_values(['room','user']).itertuples()):
    if j in (9,13):rows.append(div())
    rows.append([v.room,'U'+no(v.user)]+[fmt(q) for q in (v.f0,v.f1,v.f2,v.a0,v.a1,v.a2)])
table('Stagewise personal scores for the full method.','llrrrrrr',
      [r'Room & Participant & F1$_0$ & F1$_1$ & F1$_2$ & Acc.$_0$ & Acc.$_1$ & Acc.$_2$'],
      rows,'small','3','1.07')
sub('Order and replay capacity')
rows=[]
for v in order[order.model=='All'].sort_values('order').itertuples():
    rows.append([r'$1\to '+str(v.order//10)+r'\to '+str(v.order%10)+'$','48','24',
                 fmt(v.F1,4),fmt(v.Acc,4),fmt(v.AF,4),fmt(v.BWT,4),no(v.drops),fmt(v.loss,4),fmt(v.tail,4)])
rows.append(div())
for v in budget[budget.model=='All'].sort_values('cap').itertuples():
    rows.append(['Both','8',no(v.cap),fmt(v.F1,4),fmt(v.Acc,4),fmt(v.AF,4),
                 fmt(v.BWT,4),no(v.drops),fmt(v.loss,4),fmt(v.tail,4)])
table('Full method by arrival order and by replay capacity on matched draws.','lrrrrrrrrr',
      ['Order & Seeds & Items & F1 & Acc. & AF & BWT & Drops & Mean & Tail'],rows,'small','2.5','1.12')
text(r"""Each single-order result uses 2,304 endpoints and 4,608 arrival events.
Capacity comparisons use the same first eight seeds, giving 768 endpoints and
1,536 arrival events per capacity. At 12, 24 and 48 items, the upper-tail mean
loss is 0.649, 0.510 and 0.459 points, respectively. On this eight-seed subset the
number of declines differs by one between the two larger buffers.

The source and target partitions contribute different numbers of observations
per person. Each source test participant appears in one fold, four rotations
and both orders, or 1,536 person-specific terminal scores across 48 seeds and
four conditions. A target participant in a given room occurs once per fold
and seed for each order and condition, giving 1,152 scores.""")
title(r'S4\quad Scoring and interpretation')
sub('S4.1\\quad Averaging over people and rooms')
text(r"""Let $C$ be the six-class confusion matrix for a single participant, room,
condition and stage, with rows denoting true classes. We combine predictions
from all batches in that query set before computing either score.""")
put(r"""
\[
 F(C)=\frac{100}{6}\sum_{c=1}^{6}
 \frac{2C_{cc}}{\max(1,\sum_j C_{cj}+\sum_i C_{ic})},
 \qquad
 A(C)=100\frac{\sum_c C_{cc}}{\sum_{i,j} C_{ij}}.
\]
""")
text(r"""Let $s_t$ denote the average of the three source participants' F1 scores
at stage $t$, and let $e_t$ and $l_t$ denote the first and second arriving
target rooms. Terminal F1 is $(s_2+e_2+l_2)/3$. Accuracy uses the same weights.
We compute backward transfer (BWT) and average forgetting (AF) in F1 points
for each trajectory before averaging. Writing $[x]_+=\max(0,x)$ gives""")
put(r"""
\begin{align*}
  \mathrm{BWT} &= \tfrac12[(s_2-s_0)+(e_2-e_1)],\\
  \mathrm{AF}  &= \tfrac12\{[\max(s_0,s_1)-s_2]_+ + [e_1-e_2]_+\}.
\end{align*}
""")
text(r"""Positive BWT measures improvement on the two previously seen domains.
AF counts only decreases relative to prior best scores on those domains.
The two summaries can both be positive. The second target supplies no later
retention observation.""")
sub('S4.2\\quad Arrival risk and repeated observations')
text(r"""The personal changes are $\Delta_1=e_1-e_0$ and $\Delta_2=l_2-l_1$.
A decline has $\Delta<-10^{-9}$ in F1 points. Mean averages
$[-\Delta]_+$ over every arrival, including zero losses. Tail averages
the largest $\lceil n/10\rceil$ nonnegative losses within the displayed
group. Fix counts wrong-to-right decisions at arrival, and Harm counts
right-to-wrong decisions. Changes between two incorrect labels enter neither
count. These are counts of evaluated predictions across repeated observations.""")
rows=[
    ['Full comparison',4608,9216,922],
    ['One source fold',1536,3072,308],
    ['One query condition',1152,2304,231],
    ['One arrival order',2304,4608,461],
    ['One target participant in one room',r'---',1152,116],
    ['One replay capacity on eight seeds',768,1536,154]]
table('Denominators per method. The dash marks a personal analysis.','lrrr',
      ['Scope & Endpoints & Arrivals & Tail size'],rows,'small','3','1.07')
text(r"""In either 48-seed experiment, $48\times3\times4\times2=1{,}152$ streams
combine seeds, source folds, query rotations and orders. Each stream is
evaluated in four query conditions. The two target arrivals therefore
contribute $1{,}152\times2\times(720+720+420+420)=5{,}253{,}120$ scored
predictions per method. The same recordings recur across seeds, folds,
conditions and methods. Seeds describe changes in sampling within this
cohort. The two experiments share participants and source models.""")
put(r'\end{document}')
assert N==13
def wrap_tex(line):
    if len(line)<=96:
        return line
    if ' & ' in line:
        parts=line.split(' & ')
        out=[parts[0]]
        for q in parts[1:]:
            if len(out[-1])+len(q)+3>93:
                out[-1]+=' &'
                out.append('    '+q)
            else:
                out[-1]+=' & '+q
        return '\n'.join(out)
    if '\\nobreak\\smallskip' in line:
        return line.replace(r'\par\nobreak\smallskip','\n  '+r'\par\nobreak\smallskip')
    if line.startswith(r'\noindent\textbf{Table S'):
        return line.replace('} ','}\n  ',1)
    return line
doc='\n'.join(wrap_tex(line) for line in '\n'.join(s).splitlines())+'\n'
assert doc.isascii() and '??' not in doc
(HERE/'Supplementary.tex').write_text(doc,encoding='utf-8',newline='\n')
print('Wrote',N,'tables. Longest line',max(map(len,doc.splitlines())))

