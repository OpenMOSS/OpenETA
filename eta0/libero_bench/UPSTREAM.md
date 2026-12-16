# Bundled LIBERO semantics and passive completion feedback

This package carries the LIBERO runtime used by OpenETA, extracted from
OpenETA-Benchmark commit `c39883cd94c3b413c19e048ab82317fc6e024fa1`.
Installation and execution use bundled resources and public PyPI dependencies;
the original repository is provenance, not a runtime or installation source.

The original source-file digests are recorded in `UPSTREAM.json`. Python changes
are namespace/resource lookup, limiting the bundled-pack registry to LIBERO,
and formatting. The task pack and both schemas are retained byte for byte.

The semantic pack stays at version **0.3.2**, canonical SHA-256
`1325eeaca2d9eb257b788bf3732108426798a4fadb819cbb0f1a639fda7bd94f`.
It contains the same 130 tasks, revised instructions, native goal descriptors,
LIBERO revision and source hashes. The `openeta_bench.*` wire schema names are
retained for saved logs, completion receipts and frozen evaluation compatibility.
Queries read sealed native evidence; they do not run extra predicates or advance
physics. Episode/action correlation, pending/stale/error handling, query budgets,
source attestation and the null treatment of unobserved leaf conditions remain.

The source namespace is now `eta0.libero_bench`. Historical frozen runners may
link this directory as `openeta_bench`; resource loading supports that alias.
The public `libero` installation extra remains accepted for existing commands.

## Attribution

The runtime was developed by the OpenETA team and is distributed with OpenETA's
Apache-2.0 license (full text in `data/licenses/OpenETA-Apache-2.0.txt`). LIBERO task
identities and native-source bindings refer to Lifelong Robot Learning's LIBERO,
revision `8f1084e3132a39270c3a13ebe37270a43ece2a01`; the upstream MIT notice is
retained in `data/licenses/LIBERO-MIT.txt`. Simulator code and assets are obtained
from the original LIBERO checkout and are not included here.

The original task-pack provenance is preserved. Seven region/relation
clarifications drew on BenchMend (metadata revision
`f51d70fbf8ae35ad57fbbd7a0edeb45f946b8fde`) and were independently rewritten;
appearance descriptions were reviewed against native models/textures. The
BenchMend metadata, recordings and trajectories are not redistributed by this
package. No upstream material is relicensed by this notice.
