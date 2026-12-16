"""Entry point: ``python -m hojo_jp.data.pipeline --config configs/data/xxx.yaml``."""

import sys

from hojo_jp.data.pipeline.cli import main

sys.exit(main())
