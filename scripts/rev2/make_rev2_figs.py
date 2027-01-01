"""Render Revision 2 figure variants using the paper's existing visual style."""
from rev2_common import ROOT, R1, OUT, read
import argparse
import logging
import warnings
import numpy as np
import make_rev1_figs as R

P, plt = R.P, R.plt
PRD, ML = R.PRD, R.ML
PRD_STEMS = tuple(s.removesuffix("_rev1")+"_rev2" for s in R.PRD_STEMS)
ML_STEMS = tuple(s.removesuffix("_rev1")+"_rev2" for s in R.ML_STEMS)


def coverage_source(data):
    masses = {}
    for mass, block in data["masses"].items():
        values = block["views"]["all"]["regions"]
        tags = {}
        for name, tag in zip(R.TAGS, ("lgbm","part")):
            tags[name] = {"regions":{r:dict(track_share_pct=v["track_pct"],c_flip_pct=v[tag],
                                           c_flip_boot_sd_pct=v[tag+"_event_sd_pp"]) for r,v in values.items()}}
        masses[mass] = {"views":{"all":tags}}
    return {"masses":masses}


def switches(ax, data, compact=False):
    modes = ("TT","TF","FT","FF","B_strict")
    x = np.arange(7)
    ax.axhline(0,color=".5",lw=.8,ls="--")
    for i,(tag,col,mark) in enumerate(zip(R.TAGS,R.COLORS,R.MARKERS)):
        q = tag+"_B"
        rows = [data["old"]["bc"]["masses"]["40"]["switches_085"][k]["totals"]["all"][q] for k in modes]
        local = data["r5"]["budgets"]["40"]["all"][q]
        rows += [local[k] for k in ("R5_local_only","R5_plus_global_abs")]
        old = data["old"]["a"]["masses"]["40"]["delta_r1_zero_predrop"]["p4"]
        linear = [old[k][tag]["total_pct"] for k in (*modes,"R5_only","R5_only")]
        shift = (-1 if i==0 else 1)*.24
        ax.errorbar(x+shift, [100*v["central"] for v in rows],
                    yerr=100*np.array([[v["total_down"] for v in rows],[v["total_up"] for v in rows]]),
                    fmt=mark,ms=3.0,lw=.9,capsize=1.6,color=col)
        ax.plot(x+shift/3,linear,"d",ms=3.0,mec=col,mfc="white",mew=.8)
    labels = ["TT","TF","FT","FF","B\nstrict","R5\nlocal","R5+\nscale"] if compact else [
        "TT","TF","FT","FF","B strict","R5\nlocal","R5 +\nscale"]
    ax.set_xticks(x,labels,fontsize=8.1 if compact else 8.8)
    ax.set_xlim(-.52,6.52)
    ax.set_ylim(-8.6,9.)
    ax.set_yticks([-8,-4,0,4,8])
    ax.set_ylabel("Relative efficiency shift [%]",loc="top",fontsize=9.2)
    P.cat(ax)
    R.grid(ax)


def linear_handle():
    return R.Line2D([],[],color=".2",marker="d",mfc="white",lw=0,ms=4,label="Zero pre-drop, linear")


def fig11(data):
    fig=plt.figure(figsize=(7,3.83))
    left=fig.add_gridspec(2,1,left=.084,right=.460,top=.78,bottom=.205,hspace=.42)
    for pos,mass in enumerate(("40","15")):
        ax=fig.add_subplot(left[pos])
        R.coverage_bars(ax,data["coverage"],mass)
        ax.set_title("(a) Flip coverage · m40" if pos==0 else "m15",loc="left")
        ax.set_ylabel("Share [%]",loc="top",fontsize=9.6)
    right=fig.add_axes([.56,.205,.417,.575])
    switches(right,data)
    right.set_title("(b) m40 switch scan · base 0.85",loc="left")
    R.legend(fig,R.coverage_handles(),3,.264,.931,fontsize=8.6)
    R.legend(fig,R.switch_handles()[:2]+[linear_handle()],3,.768,.931,fontsize=8.6)
    m=data["flip"]["masses"]["40"]
    condition=m["R5_pt"]["truth"]
    pairs=[[row[t]["all_flip_pct"] for t in ("lgbm","part")] for row in (condition["1_to_4"],condition["ge4"])]
    fig.text(.084,.078,f"m40 R5 share of all flips (BDT / ParT)   1 to <4 GeV: {pairs[0][0]:.2f}% / {pairs[0][1]:.2f}%"
             f"    ≥4 GeV: {pairs[1][0]:.2f}% / {pairs[1][1]:.2f}%",fontsize=8.8)
    fig.text(.084,.036,"Momentum uses truth tracks. Flip whiskers show event SD. Switch whiskers show total errors.",fontsize=8.8)
    R.header(fig)
    return fig


def vertex_handle(data):
    es=data["eq"]["paired"]["40"]["eps_S_vertex"]
    return R.Line2D([],[],color=R.VTX,marker="^",ms=3.3,lw=1.1,label=f"Vertex (fixed {100*es:.1f}%)")


def loss_panel(ax, data):
    R.efficiency_panel(ax,data["old"]["d"]["masses"]["40"])
    row=data["eq"]["paired"]["40"]
    points=sorted((float(k),v) for k,v in row["points"].items() if k!="vtx")
    for tag,col in zip(R.TAGS,R.COLORS):
        for rho in (0,1):
            x=np.array([100*v[0] for v in points])
            loss=np.array([v[1][tag][f"rho{rho}"]["mean_pct"] for v in points])
            total=np.array([v[1][tag][f"rho{rho}"]["total_sd_pp"] for v in points])
            ax.fill_between(x,loss-total,loss+total,color=col,alpha=.12,lw=0,zorder=2)
    for rho in (0,1):
        v=row["points"]["vtx"]["vertex"][f"rho{rho}"]
        ax.errorbar(100*row["eps_S_vertex"],v["mean_pct"],yerr=v["total_sd_pp"],
                    fmt="none",color=R.VTX,capsize=2,lw=.85,zorder=5)
    ax.set_ylim(.77,3.08)


def fig12(data):
    fig=R.fig12(data["old"])
    ax=fig.axes[0]
    ax.clear()
    loss_panel(ax,data)
    ax.set_title("(a) Equal signal efficiency · m40",loc="left")
    fig.legends[0].remove()
    R.legend(fig,R.efficiency_handles()[:2]+[vertex_handle(data)],3,.295,.926,fontsize=8.8)
    fig.texts[0].set_text("Loss for 1% removal. Bands and vertex bars show total SD. Background bars show seed SD.")
    return fig


def fig13(data):
    old=dict(data["old"], **{"3d":data["inner"]})
    fig=R.fig13(old)
    fig.set_size_inches(7,5.18)
    null,beta,delta,purity,width=fig.axes
    null.remove()
    fig.legends[-2].remove()  # inherited null legend
    beta.set_position([.102,.723,.405,.133])
    delta.set_position([.102,.562,.405,.133])
    beta.set_ylim(.012,.194)
    matrix=old["3c"]["matrix_2d_yield_x_psat"]
    ps=sorted(matrix,key=int)
    alt=[matrix[p]["alt_thr_lambda_allz"] for p in ps]
    beta.plot([int(p) for p in ps],[row["beta1"] for row in alt],
                          marker="D",ms=3,mfc="white",color=P.P10[8],lw=.95,ls="--",label="Alt. fit (diagnostic)")
    delta.plot([int(p) for p in ps],[100*row["m40_A_lgbm"] for row in alt],
               marker="D",ms=3,mfc="white",color=P.P10[8],lw=.95,ls="--")
    purity.set_position([.66,.514,.313,.342])
    width.set_position([.66,.112,.313,.342])
    purity.set_ylim(0,18.3)
    purity.set_yticks([0,4,8,12,16])
    ctrl=fig.add_axes([.19,.116,.317,.351])
    descriptions=[
        ("Mother pT tilt",("pt_tilt_p0p5","pt_tilt_m0p5")),
        ("Mother eta tilt",("eta_tilt_p0p3",)),
        ("V0-unmatched proxy",("lambda_bg_nonv0_2x","lambda_bg_nonv0_3x")),
        ("Mass shoulder",("lambda_bg_mass_2x","lambda_bg_mass_3x")),
        ("Resolution / recut",("res_smear_recut",)),("Pileup",("pileup_shift",)),("Density",("density_shift",))]
    for index,(label,keys) in enumerate(descriptions):
        values=[100*old["3b"][k]["delta_m40_A_lgbm"] for k in keys]
        y=index+np.linspace(-.16,.16,len(keys)) if len(keys)>1 else [index]
        ctrl.barh(y,values,height=.27 if len(keys)>1 else .40,color=P.PURPLE if index==3 else P.BLUE,
                  alpha=.9)
    ctrl.axvline(0,color=".22",lw=.85)
    ctrl.set_yticks(range(7),[v[0] for v in descriptions],fontsize=8.5)
    ctrl.invert_yaxis()
    ctrl.set_xlim(-1.7,6.2)
    ctrl.set_xticks([-1,0,2,4,6])
    P.cat(ctrl,"y")
    ctrl.set_xlabel("Null shift, m40 BDT A [pp]",loc="right",fontsize=9.2)
    # Keep the yield legend over the left matrix with room for the figure title.
    handles=beta.get_legend_handles_labels()[0]
    fig.legends[0].remove()
    R.legend(fig,handles,4,.46,.941,fontsize=8.8)
    fig.text(.055,.036,"Paired proxy and shoulder bars show 2× and 3× boosts from top to bottom.",fontsize=8.8)
    return fig


def heldout(data):
    table=data["holdout"]["classes"]
    src={k:{"model_sat":{"mvn_sim_band_68":v["model_sat"]["mvn68"],
                        "nu_eff_rms_formula":v["model_sat"]["nu_eff"]}} for k,v in table.items()}
    fig=R.heldout(dict(holdout=src))
    ax=fig.axes[-1]
    classes=("inner","pt","logo_tasks")
    for j,c in enumerate(classes):
        common=table[c]["model_sat"]["common_model_rms"]
        for i,p in enumerate(P.PRED):
            ax.lines[4*j+i].set_ydata([common[p]])
    ax.set_ylim(0,3.05)
    ax.set_title("(d) Common-subset RMS",loc="left",fontsize=9.1)
    ax.set_xticks(range(3),["|d₀|\n16 tasks","pT\n5 tasks","LOGO\n9 tasks"],fontsize=8.6)
    return fig


def ml1(data):
    fig=R.ml_coverage({"a":data["coverage"]})
    fig.set_size_inches(5.5,2.78)
    fig.texts[0].set_text("Flip whiskers show event SD.")
    pt=data["flip"]["masses"]["40"]["R5_pt"]["truth"]["ge4"]
    fig.text(.077,.095,f"R5 flips at true pT ≥4 GeV (BDT / ParT)   {pt['lgbm']['all_flip_pct']:.2f}% / "
             f"{pt['part']['all_flip_pct']:.2f}% of all flips",fontsize=8.6)
    return fig


def ml2(data):
    fig=plt.figure(figsize=(5.5,3.00))
    a=fig.add_axes([.102,.245,.362,.455])
    b=fig.add_axes([.61,.245,.368,.455])
    loss_panel(a,data)
    a.set_xlabel(r"$\varepsilon_\mathrm{S}$ [%]",loc="right")
    a.set_title("(a) Equal-efficiency loss",loc="left")
    switches(b,data,compact=True)
    b.set_title("(b) Switch scan · base 0.85",loc="left")
    R.header(fig)
    R.legend(fig,R.efficiency_handles()[:2]+[vertex_handle(data)],3,.29,.930,fontsize=8.25,columnspacing=.65)
    R.legend(fig,R.efficiency_handles()[3:],2,.285,.861,fontsize=9.1)
    R.legend(fig,[linear_handle()],1,.793,.930,fontsize=8.6)
    fig.text(.102,.066,"m40. Loss for 1% removal. Bands and vertex bars show total SD.",fontsize=8.8)
    fig.text(.102,.019,"Switch whiskers show total errors.",fontsize=8.8)
    return fig


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("figures",nargs="*")
    args=ap.parse_args()
    names=PRD_STEMS+ML_STEMS
    funcs=dict(zip(names,(fig11,fig12,fig13,heldout,ml1,ml2)))
    summary=read(R1/"rev1_compute_summary.json")["packages"]
    old=dict(a=summary["pkg1a_flips"],bc=summary["pkg1bc_switches_predrop"],d=summary["pkg1d_equal_es_curves"])
    old.update({f"3{k}":read(R1/f"pkg3{k}.json") for k in ("b","c","d")})
    keys=dict(flip="flips_coverage",r5="r5_toys",eq="rho_eqes",inner="inner_radius",holdout="holdout_highpt")
    data={k:read(OUT/f"rev2_{v}.json") for k,v in keys.items()}
    data.update(old=old,coverage=coverage_source(data["flip"]))
    R.style()
    font_log=logging.getLogger("matplotlib.font_manager")
    handler=R.FontWarnings(logging.WARNING)
    font_log.addHandler(handler)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error",message=r".*Glyph.*missing from font.*")
            for name in args.figures or names:
                fig=funcs[name](data)
                path=(PRD if name in PRD_STEMS else ML)/name
                fig.savefig(path.with_suffix(".pdf"),dpi=300,metadata={"CreationDate":None})
                fig.savefig(path.with_suffix(".png"),dpi=300)
                plt.close(fig)
                print(f"Wrote {path}",flush=True)
    finally:
        font_log.removeHandler(handler)


if __name__=="__main__":
    main()
