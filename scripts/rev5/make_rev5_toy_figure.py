"""Redraw PRD Fig. 13(a) with consistent track-loss injection axes."""
from rev5_common import R4_TOYS, ROOT, TOYS, np, read, sha256
from make_rev4_toy_figs import HEADER, build as build_r4, layout_input, layout, prd

OLD = 'paper/figs/fig10_pseudoexperiments_app_rev4'
FIGURE = ROOT / 'paper/figs/fig10_pseudoexperiments_app_rev5'


def build(audit, r4):
    points = audit['taggers']['BDT']['truth']
    np.testing.assert_array_equal(points['full_truth'], r4['taggers']['BDT']['truth'])
    fig, _ = build_r4(layout_input(r4), OLD)
    ax = fig.axes[0]
    x, y10, y05 = [100*np.asarray(points[k]) for k in ('truth085_loss', 'truth090', 'truth095')]
    ten, five, diagonal = ax.lines
    ten.set_data(x, y10)
    five.set_data(x, y05)
    limit = 1.1*max(np.abs(v).max() for v in (x, y10, y05))
    diagonal.set_data([-limit, limit], [-limit, limit])
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit),
           xlabel="track-loss efficiency shift, 15% removal [%]",
           ylabel="track-loss efficiency shift [%]")
    details = layout(fig)
    assert details['width_in'] == 7 and details['min_font_pt'] >= 7.5, details
    assert not details['text_outside_canvas'] and not details['text_overlaps'], details
    return fig, details


def main():
    audit = read(TOYS)
    source = sha256(TOYS)
    r4_source = sha256(R4_TOYS)
    assert audit['source_sha256'][R4_TOYS.name] == r4_source
    fig, details = build(audit, read(R4_TOYS))
    fig.savefig(FIGURE.with_suffix('.pdf'), metadata=dict(CreationDate=None, Subject=source, Keywords=r4_source))
    fig.savefig(FIGURE.with_suffix('.png'), dpi=300, metadata=dict(ToySourceSHA256=source, R4ToySourceSHA256=r4_source))
    prd.plt.close(fig)
    print(f'Figure 13 at {details["width_in"]} in, minimum text {details["min_font_pt"]:.2f} pt')


if __name__ == '__main__':
    main()
