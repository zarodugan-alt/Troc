"""Phase-1 data pipeline (ARCH §7).

Pure-stdlib modules so unit tests run anywhere; actual fetching happens in
Actions/Kaggle jobs (this sandbox has no outbound web access).
"""

from .sources import SOURCES, Source, get_source, BLOCKED_SOURCES  # noqa: F401
from .clean import strip_gutenberg, normalize_text, quality_score, is_junk  # noqa: F401
from .dedup import shingle, minhash_sig, jaccard_est, near_dup_groups  # noqa: F401
from .fertility import detect_script, tokens_of, chars_per_token, fertility_report, fertility_gate  # noqa: F401
from .manifest import write_shard, append_manifest, verify_manifest  # noqa: F401
