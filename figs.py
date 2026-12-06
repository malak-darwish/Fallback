"""
figs.py - LAPTOP. Draws the paper's figures (Figures 1-4, A1, A2) at 300 dpi into figures/.
Inputs (all written by the other scripts into results/):
  results/main_table.csv          (eval.py)       -> Figure 2, Figure A2
  results/failure_categories.csv  (eval.py)       -> Figure 4
  results/pilot4_test.csv         (pilot4.py --split test, renamed) -> Figure A1
Figure 1 is a diagram. Figure 3 uses the gate-replay numbers printed by gate_study.py (B = 600),
copied in below.
Run:  python figs.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pandas as pd, numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
OUT="figures/"
RES="results/"
os.makedirs(OUT, exist_ok=True)

# ---------------- Fig 1: pipeline
fig, ax = plt.subplots(figsize=(7.0, 2.9)); ax.axis("off"); ax.set_xlim(0,100); ax.set_ylim(0,42)
def box(x,y,w,h,t,c="#e8eef7",ec="#3b5b8c",fs=8.2,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=c,ec=ec,lw=1))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else None)
def arr(x1,y1,x2,y2,ls="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=10,lw=1,color="#333",linestyle=ls))
ax.text(1,40,"Offline, once per document",fontsize=8.5,fontweight="bold",color="#3b5b8c")
ax.text(1,18.5,"Online, per question",fontsize=8.5,fontweight="bold",color="#8c3b3b")
box(1,25,15,10,"Long document X")
box(21,25,22,10,"LLMLingua-2 classifier\n(mBERT, p_keep per word)")
box(48,25,20,10,"Select at rate r\n(per-window threshold)")
box(73,23,26,14,"Cache per chunk c_j:\noriginal c_j, kept words,\nremoved words + positions,\nembeddings",c="#eef5e8",ec="#4f7a3a")
arr(16.5,30,20.5,30); arr(43.5,30,47.5,30); arr(68.5,30,72.5,30)
box(1,3,13,10,"Question q",c="#f7ece8",ec="#8c3b3b")
box(19,3,21,10,"Gate: restore?\n(drop-aware / random /\nself-check / always)",c="#f7ece8",ec="#8c3b3b",fs=7.6)
box(45,3,22,10,"Where: rank chunks (RRF),\nrestore dropped words\n±25 words of q-terms",c="#f7ece8",ec="#8c3b3b",fs=7.6)
box(72,3,12,10,"Context X'\n|X'| ≤ |X~|+B",c="#f7ece8",ec="#8c3b3b",fs=7.6)
box(88,3,11,10,"Reader\n(Qwen2.5-7B)",c="#f7ece8",ec="#8c3b3b",fs=7.6)
arr(14.5,8,18.5,8); arr(40.5,8,44.5,8); arr(67.5,8,71.5,8); arr(84.5,8,87.5,8)
ax.text(42.5,14.5,"yes",fontsize=7,ha="center"); ax.text(30,0.2,"no → compressed text only",fontsize=7,ha="center")
arr(86,22.5,58,13.5,ls="--"); ax.text(80,15.2,"lookup by chunk id",fontsize=7,color="#4f7a3a")
fig.tight_layout(); fig.savefig(OUT+"fig1_pipeline.png",dpi=300,bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 2: main figure
t=pd.read_csv(RES+"main_table.csv")
SHOW=[("compressed_only@0.2","Compressed, rate 0.2","#555555","o"),("compressed_only@0.33","Compressed, rate 0.33","#999999","o"),
("full@1","Full context","black","s"),("always_fine@0.2/B600","Always restore, word, B=600","#1f77b4","^"),
("always_fine@0.2/B1200","Always restore, word, B=1200","#1f77b4","v"),("always_chunk@0.2/B1200","Always restore, chunk, B=1200","#17becf","D"),
("drop_gated_fine@0.2/B1200","Drop-aware gate, B=1200","#d62728","*"),("random_fine@0.2/B1200","Random gate, B=1200","#9467bd","X"),
("selfcheck_fine@0.2/B600","LLM self-check, B=600","#2ca02c","P")]
T={"hotpotqa":"HotpotQA","musique":"MuSiQue","narrativeqa":"NarrativeQA"}
fig,axes=plt.subplots(1,3,figsize=(7.0,2.75)); H={}
for ax,ds in zip(axes,T):
    g=t[t.dataset==ds].set_index("condition")
    line=["compressed_only@0.2","compressed_only@0.33","full@1"]
    ax.plot(g.loc[line,"tokens"]/1000,g.loc[line,"F1"],"--",color="#bbb",lw=1.1,zorder=1)
    for c,l,col,m in SHOW:
        r=g.loc[c]; H[l]=ax.errorbar(r.tokens/1000,r.F1,yerr=[[r.F1-r.CI_lo],[r.CI_hi-r.F1]],fmt=m,color=col,ms=9 if m=="*" else 5,capsize=1.5,elinewidth=0.6,alpha=.9)
    ax.set_xscale("log"); ax.set_title(T[ds],fontsize=9.5); ax.set_xlabel("Reader tokens / question (×1000, log)",fontsize=7.5)
    ax.tick_params(labelsize=7); ax.grid(alpha=.25,which="both")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); ax.xaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    for lab in ax.xaxis.get_minorticklabels(): lab.set_fontsize(6)
axes[0].set_ylabel("F1 (higher is better)",fontsize=8)
lh=plt.Line2D([],[],ls="--",color="#bbb")
fig.legend([lh]+list(H.values()),["Compress less (0.2→0.33→full)"]+list(H),loc="upper center",bbox_to_anchor=(0.5,0.02),ncol=4,fontsize=6.8,frameon=False)
fig.tight_layout(); fig.savefig(OUT+"fig2_main.png",dpi=300,bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 3: gate replay (gate_study, B=600, dev+test pooled)
x=[0,20,30,50,100]
never,always=27.46,33.31
curves={"Random gate":([never,28.63,29.22,30.39,always],"gray","--","o"),
"Drop-aware (ours)":([never,28.62,29.67,30.10,always],"#d62728","-","*"),
"Reader unconfidence (min)":([never,28.56,29.13,31.26,always],"#1f77b4","-","^"),
"Learned, all signals (GB)":([never,28.70,30.35,31.57,always],"#ff7f0e","-","s")}
fig,ax=plt.subplots(figsize=(4.4,2.9))
ax.plot([0,20,30,50],[never,39.46,39.46,39.46],color="black",lw=1.6,marker="o",ms=3,label="Oracle (hindsight)")
for k,(v,c,ls,m) in curves.items(): ax.plot(x,v,ls,color=c,marker=m,ms=5 if m=="*" else 3.5,lw=1.2,label=k)
ax.set_xlabel("Questions restored (%)"); ax.set_ylabel("F1 (higher is better)"); ax.grid(alpha=.25)
ax.legend(fontsize=6.8,loc="upper right",bbox_to_anchor=(1.0,0.86))
ax.text(100,32.95,"always\nrestore",fontsize=6.8,ha="center",va="top"); ax.text(1.5,27.0,"never",fontsize=6.8)
fig.tight_layout(); fig.savefig(OUT+"fig3_gates.png",dpi=300,bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 4: failures
f=pd.read_csv(RES+"failure_categories.csv",index_col=0)
cats=[("lost: RECOVERED","Recovered","#2ca02c"),("lost: gate did not fire","Gate did not fire","#d62728"),
("lost: fired, answer not restored","Fired, answer not restored","#ff7f0e"),("lost: restored, reader still wrong","Restored, reader still wrong","#9467bd")]
cols=["hotpotqa","musique","narrativeqa"]; tot=sum(f.loc[c[0],cols] for c in cats)
fig,ax=plt.subplots(figsize=(4.2,2.9)); b=np.zeros(3)
for k,l,c in cats:
    v=f.loc[k,cols].values; ax.bar([T[x] for x in cols],v,bottom=b,color=c,label=l)
    for i,(bb,vi) in enumerate(zip(b,v)):
        if vi>=2: ax.text(i,bb+vi/2,str(int(vi)),ha="center",va="center",fontsize=7.5,color="white")
    b+=v
for i,n in enumerate(tot.values): ax.text(i,n+0.4,f"n={int(n)}",ha="center",fontsize=7)
ax.set_ylabel("Lost-answer questions (count)"); ax.set_ylim(0,32); ax.legend(fontsize=7,loc="upper left")
fig.tight_layout(); fig.savefig(OUT+"fig4_failures.png",dpi=300,bbox_inches="tight"); plt.close(fig)

# ---------------- Fig A1: restore budget (pilot4 test)
df=pd.read_csv(RES+"pilot4_test.csv")
fig,ax=plt.subplots(figsize=(4.2,2.7))
for s,l,c,m in (("chunk","Whole chunks","#17becf","D"),("win25+fill","Word-level (±25 words)","#1f77b4","^")):
    g=df[df.strategy==s].groupby("budget").recovered.agg(["mean","count"]); se=np.sqrt(g["mean"]*(1-g["mean"])/g["count"])
    ax.errorbar(g.index,100*g["mean"],yerr=196*se,marker=m,color=c,capsize=2,label=l)
ax.set_xscale("log",base=2); ax.set_xticks([300,600,1200,2400],["300","600","1200","2400"])
ax.set_xlabel("Restore budget B (extra reader tokens)"); ax.set_ylabel("Lost answers back in context (%)"); ax.grid(alpha=.25); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT+"figA1_budget.png",dpi=300,bbox_inches="tight"); plt.close(fig)

# ---------------- Fig A2: cost over K
fig,ax=plt.subplots(figsize=(4.2,2.7)); K=np.arange(1,11); g=t[t.dataset=="narrativeqa"].set_index("condition")
for c,l,col,ls in (("full@1","Full context","black","-"),("compressed_only@0.33","Compressed 0.33","#999","-"),("always_fine@0.2/B600","Compressed 0.2 + restore 600","#1f77b4","-"),("compressed_only@0.2","Compressed 0.2","#555","--")):
    r=g.loc[c]; ax.plot(K,K*r.tokens/1000,ls,color=col,marker="o",ms=2.5,label=f"{l} (F1 {r.F1:.1f})")
ax.set_xlabel("Questions asked about one story (K)"); ax.set_ylabel("Total reader tokens (×1000)"); ax.grid(alpha=.25); ax.legend(fontsize=6.8)
fig.tight_layout(); fig.savefig(OUT+"figA2_cost.png",dpi=300,bbox_inches="tight"); plt.close(fig)
print("ok")