# Third-party notices and code provenance

Recorded on 2026-12-10. Original copyright and license notices remain in
their source files. This document records provenance and local changes;
it does not replace a license or grant rights on behalf of upstream authors.

## HamGNN foundation and HamGNNGW extensions

HamGNNGW builds upon [HamGNN](https://github.com/QuantumLab-ZY/HamGNN),
developed by its original authors. The source checkout used for this work
has local Git revision `89b4860e28b8bf7ea7ea08f677e5fc4987aeb394`.
The upstream contributor and project-leader lists are retained in README.md.
The original package metadata credits Yang Zhong; that credit is retained.

The HamGNNGW research extensions include frequency-conditioned self-energy
learning, Hamiltonian/self-energy training-target selection, H/SE graph keys,
water graph preparation, and analytic-continuation, spectrum and figure workflows.
The comparison in `third_party/hamgnn_file_comparison.json` identifies modified
and added core Python files relative to that HamGNN revision. Before adding
these notices, nine existing core Python files differed and four were added.
Modified files now carry a HamGNNGW modification notice; the recorded date is
the notice date, not a claim that every historical edit was made on that date.

### Upstream license discrepancy and resolution

At the fixed HamGNN revision above, `LICENSE` contains the GNU GPL version 3
text, while `setup.py` declares `MIT`. Both were verified against the public
fixed-revision sources on 2026-12-10. The original LICENSE is retained byte
for byte; the original setup.py is retained as evidence in
`third_party/evidence/HamGNN_upstream_setup.py.txt`.
The upstream maintainers have confirmed that the applicable grant is
GPL-3.0-or-later. Accordingly, this release's package metadata and citation
metadata use the SPDX identifier `GPL-3.0-or-later`. The historical MIT field
in the upstream setup.py remains documented as provenance, while the current
release follows the confirmed GPL grant. Neither this notice nor the permissive
licenses of dependency packages changes that upstream licensing decision.

## Incorporated third-party components

License references below identify collected upstream texts. They do not
identify the exact historical versions originally incorporated into HamGNN.
The exact upstream revision of each vendored component has not been established.
All six directories below are already present in the fixed HamGNN revision.
Against that revision, the included Python files are unchanged apart from
`nequip/data/_keys.py`, which contains local data-key changes. Local package
names and import adjustments may predate this snapshot; their original authors
and dates have not been reconstructed.

| Component / upstream | Included path under `HamGNN_v_2_1/toolbox/` | Collected license text |
| --- | --- | --- |
| [MACE](https://github.com/ACEsuit/mace) | `mace/` | MIT; `third_party/licenses/mace.txt` |
| [NequIP](https://github.com/mir-group/nequip) | `nequip/` | MIT; `third_party/licenses/nequip.txt` |
| [Allegro](https://github.com/mir-group/allegro) | `allegro/` | MIT; `third_party/licenses/allegro.txt` |
| [pykan](https://github.com/KindXiaoming/pykan) | `kan/` | MIT; `third_party/licenses/kan.txt` |
| [efficient-kan](https://github.com/Blealtan/efficient-kan) | `efficient_kan/` | MIT; `third_party/licenses/efficient_kan.txt` |
| [fast-kan](https://github.com/ZiyaoLi/fast-kan) | `fastkan/` | Apache-2.0; `third_party/licenses/fastkan.txt` |

Copyright notices in the collected MIT texts credit ACEsuit/mace; The President
and Fellows of Harvard College (NequIP and Allegro); Ziming Liu (pykan); and
Huanqi Cao (efficient-kan). The fast-kan file headers credit Li, Ziyao (2024).
These notices and full license terms are preserved; this list does not replace
the complete notices or imply that copyright belongs to HamGNNGW.

The public fast-kan tree inspected on 2026-12-10, tree SHA
`17b65401c252334fffb5e63c9852dd8316d29e69`, contained LICENSE and no NOTICE
file. This observation concerns that inspected tree only: the historical
incorporated revision remains unknown. Any applicable historical NOTICE must
also be retained if identified. The included fast-kan Python files are unchanged
relative to the fixed HamGNN revision, and their Apache-2.0 headers are intact.

## Nested origins identified in retained source comments

| Origin | Included location | Retained text / review status |
| --- | --- | --- |
| [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) | `toolbox/nequip/utils/torch_geometric/` and `toolbox/mace/tools/torch_geometric/` | Their READMEs describe a trimmed and modified subset; MIT text from 2.0.1 in `third_party/licenses/torch_geometric.txt`. Exact source revision unknown. |
| [pytorch_runstats](https://github.com/mir-group/pytorch_runstats) and [torch_scatter](https://github.com/rusty1s/pytorch_scatter) | `toolbox/mace/tools/scatter.py` | Source docstring credits both; MIT texts in `third_party/licenses/pytorch_runstats.txt` and `torch_scatter.txt`. Exact source revisions unknown. |
| [PyTorch](https://github.com/pytorch/pytorch) | `toolbox/nequip/nn/_graph_mixin.py` | Source comment identifies code copied from `torch.nn.Sequential`; complete upstream license text from v2.5.1 in `third_party/licenses/pytorch.txt`. Retrieval version is not a claim of source version. |
| [Torch optim](https://github.com/torch/optim) | `toolbox/kan/LBFGS.py` | Comments identify ports of `polyinterp.lua` and `lswolfe.lua`; BSD text in `third_party/licenses/torch_optim.txt`. Exact incorporated revision unknown. |
| ASE-related thermostat implementation | `toolbox/nequip/ase/nosehoover.py` | Original docstring credits Jonathan Mailoa and adaptation by Simon Batzner and mentions the ASE Langevin outline. These credits are retained; any separately applicable historical source terms still need verification. |

Locations in the table are relative to `HamGNN_v_2_1/`. The inherited header of
`nn/tensor_decomposition.py` also describes modified code based on
*Nature Communications* 14, 2848 (2023). That citation is retained; the header
alone does not establish an external source-code repository or license.
Its source provenance remains a review item rather than an invented grant.

## Dependencies, model assets and excluded software

Installed packages such as PyTorch and e3nn have their own licenses. Most are
dependencies, not redistributed package source in this snapshot; the copied
snippets identified above are recorded separately. No license of an installed
dependency changes the license of incorporated HamGNN or third-party files.
MACE utilities contain optional model-download functions with model-specific
terms. No downloaded MACE model weights are included; the source-code MIT
license does not grant rights to separately obtained model assets.

The FHI-aims readers process user-supplied input/output data. FHI-aims program
source, executables and species/basis files are excluded from this release.
Large training archives and research checkpoints are also distributed separately.

## Evidence and remaining review

`third_party/provenance.json` maps included paths to retrieved license texts,
URLs and SHA-256 hashes. `third_party/evidence/` records this review's retrieval
results and inspected trees. Unresolved historical revisions and any missing
historical copyright/NOTICE terms remain explicit release-review items.
Collecting contemporary license texts is not proof that all historical
obligations have been established.
