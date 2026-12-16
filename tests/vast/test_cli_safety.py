"""dry-run・予算ガード・hojo-v2 ラベルの安全装置。課金操作は FakeRunner で記録するだけで実行しない。"""

from __future__ import annotations

import subprocess
import sys

import pytest
from conftest import NOW, ROOT, instance_raw, offer_raw, set_instance, set_instances, set_offer

from tools.vast.cli import main


def _vast_calls(fake, *words):
    return [c for c in fake.calls if c[0] == "vastai" and all(w in c for w in words)]


# ---------------------------------------------------------------- create


def test_create_is_dry_run_by_default(ctx, fake, capsys):
    set_offer(fake, offer_raw(id=111))
    rc = main(["create", "--offer", "111", "--exp-id", "exp1", "--max-hours", "2"], ctx=ctx)
    assert rc == 0
    assert _vast_calls(fake, "create") == []
    assert not ctx.ledger.path.exists()
    out = capsys.readouterr().out
    assert "dry-run" in out and "hojo-v2-exp1-max2h" in out


def test_create_with_yes_creates_with_label_and_watchdog(ctx, fake):
    set_offer(fake, offer_raw(id=111))
    fake.add(["create", "instance", "111"], '{"success": true, "new_contract": 777}')
    rc = main(
        ["create", "--offer", "111", "--exp-id", "exp1", "--max-hours", "3", "--yes"], ctx=ctx
    )
    assert rc == 0
    (call,) = _vast_calls(fake, "create")
    label = call[call.index("--label") + 1]
    assert label.startswith("hojo-v2-") and label == "hojo-v2-exp1-max3h"
    onstart = call[call.index("--onstart-cmd") + 1]
    assert "D=/root/.hojo" in onstart and "$D/deadline" in onstart and str(3 * 3600) in onstart
    assert not any(a.startswith("--api-key") for a in call)
    rows = ctx.ledger.read()
    assert (
        rows[-1]["event"] == "create"
        and rows[-1]["instance_id"] == 777
        and rows[-1]["exp_id"] == "exp1"
    )
    assert rows[-1]["estimate_usd"] > 0


def test_create_refused_when_budget_exceeded(ctx, fake, capsys):
    ctx.ledger.append("manual", exp_id="old", usd=495.0)
    set_offer(fake, offer_raw(id=111, dph_total=0.5))
    rc = main(
        ["create", "--offer", "111", "--exp-id", "exp2", "--max-hours", "10", "--yes"], ctx=ctx
    )
    assert rc == 3
    assert _vast_calls(fake, "create") == []
    assert "予算" in capsys.readouterr().err


def test_create_counts_running_instances_commitment(ctx, fake):
    # 発生済みは少ないが、稼働中の台が上限まで動くと予算を食い尽くす
    ctx.ledger.append(
        "create", exp_id="big", instance_id=1, dph_total=4.0, max_hours=123.0, estimate_usd=492.0
    )
    set_offer(fake, offer_raw(id=111))
    rc = main(
        ["create", "--offer", "111", "--exp-id", "exp3", "--max-hours", "4", "--yes"], ctx=ctx
    )
    assert rc == 3 and _vast_calls(fake, "create") == []


def test_create_respects_max_cost(ctx, fake):
    set_offer(fake, offer_raw(id=111, dph_total=1.0, dph_base=0.98))
    rc = main(
        [
            "create",
            "--offer",
            "111",
            "--exp-id",
            "e",
            "--max-hours",
            "10",
            "--max-cost",
            "5",
            "--yes",
        ],
        ctx=ctx,
    )
    assert rc == 3 and _vast_calls(fake, "create") == []


def test_create_rejects_old_cuda_host(ctx, fake):
    set_offer(fake, offer_raw(id=111, cuda_max_good=12.2))
    rc = main(["create", "--offer", "111", "--exp-id", "e", "--yes"], ctx=ctx)
    assert rc == 3 and _vast_calls(fake, "create") == []


def test_create_rejects_bad_exp_id(ctx, fake):
    set_offer(fake, offer_raw(id=111))
    assert main(["create", "--offer", "111", "--exp-id", "bad id;rm", "--yes"], ctx=ctx) == 1
    assert _vast_calls(fake, "create") == []


# ---------------------------------------------------------------- hojo-v2 label guard


@pytest.mark.parametrize("label", ["cadex-sweep-1", "hojo-exp1-max4h", None, ""])
@pytest.mark.parametrize(
    "argv",
    [
        ["stop", "500", "--yes"],
        ["destroy", "500", "--yes", "--force"],
        ["status", "500"],
        ["logs", "500"],
        ["run", "500", "--", "echo", "hi"],
        ["setup", "500", "--no-clone"],
        ["sync", "500"],
        ["pull", "500"],
        ["extend", "500", "--hours", "1", "--yes"],
    ],
)
def test_non_hojo_instances_are_refused(ctx, fake, label, argv):
    set_instance(fake, instance_raw(500, label=label))
    rc = main(argv, ctx=ctx)
    assert rc == 4
    touched = [
        c
        for c in fake.calls
        if c[0] in ("ssh", "rsync") or (c[0] == "vastai" and c[1] in ("stop", "destroy"))
    ]
    assert touched == []


def test_stop_and_destroy_need_confirmation(ctx, fake):
    set_instance(fake, instance_raw(500))
    ctx.ledger.append(
        "create", exp_id="exp1", instance_id=500, dph_total=0.5, max_hours=4, estimate_usd=2
    )
    ctx.ledger.append("pull", exp_id="exp1", instance_id=500)
    # 非対話で --yes なし -> 何もしない
    assert main(["stop", "500"], ctx=ctx) == 1
    assert main(["destroy", "500"], ctx=ctx) == 1
    # 対話で入力が違う -> 何もしない
    ctx.is_tty = True
    ctx.answers.append("y")
    assert main(["destroy", "500"], ctx=ctx) == 1
    assert _vast_calls(fake, "destroy") == []
    # 正しく入力 -> 破棄
    ctx.answers.append("destroy 500")
    assert main(["destroy", "500"], ctx=ctx) == 0
    assert _vast_calls(fake, "destroy", "500")
    assert ctx.ledger.read()[-1]["event"] == "destroy"


def test_destroy_requires_pull_record(ctx, fake, capsys):
    set_instance(fake, instance_raw(500))
    ctx.ledger.append(
        "create", exp_id="exp1", instance_id=500, dph_total=0.5, max_hours=4, estimate_usd=2
    )
    assert main(["destroy", "500", "--yes"], ctx=ctx) == 2
    assert _vast_calls(fake, "destroy") == []
    assert "pull" in capsys.readouterr().err
    assert main(["destroy", "500", "--yes", "--force"], ctx=ctx) == 0
    assert _vast_calls(fake, "destroy", "500")


def test_extend_dry_run_and_budget(ctx, fake):
    set_instance(fake, instance_raw(500))
    ctx.ledger.append(
        "create", exp_id="exp1", instance_id=500, dph_total=0.5, max_hours=4, estimate_usd=2
    )
    assert main(["extend", "500", "--hours", "2"], ctx=ctx) == 0
    assert [c for c in fake.calls if c[0] == "ssh"] == []
    assert main(["extend", "500", "--hours", "2000", "--yes"], ctx=ctx) == 3
    assert main(["extend", "500", "--hours", "2", "--yes"], ctx=ctx) == 0
    assert [c for c in fake.calls if c[0] == "ssh"]
    assert ctx.ledger.read()[-1] == {**ctx.ledger.read()[-1], "event": "extend", "max_hours": 6.0}


# ---------------------------------------------------------------- watch


def test_watch_ignores_other_projects_and_flags_overtime(ctx, fake, capsys):
    set_instances(
        fake,
        [
            instance_raw(500, label="hojo-v2-exp1-max0.5h"),  # 1h 経過 > 0.5h
            instance_raw(600, label="cadex-sweep-3", start_date=NOW - 99 * 3600),
        ],
    )
    ctx.ledger.append(
        "create", exp_id="exp1", instance_id=500, dph_total=0.5, max_hours=0.5, estimate_usd=0.3
    )
    rc = main(["watch", "--enforce-stop", "--grace-minutes", "10"], ctx=ctx)
    out = capsys.readouterr().out
    assert rc == 2 and "OVER_TIME" in out and "#500" in out
    assert "600" not in out.split("(label")[0]
    stops = _vast_calls(fake, "stop")
    assert stops == [["vastai", "stop", "instance", "500"]]


def test_watch_does_not_enforce_on_unledgered(ctx, fake):
    set_instances(fake, [instance_raw(500, label="hojo-v2-exp1-max0.5h")])
    rc = main(["watch", "--enforce-stop"], ctx=ctx)
    assert rc == 2 and _vast_calls(fake, "stop") == []


# ---------------------------------------------------------------- misc


def test_python_m_help_works():
    r = subprocess.run(
        [sys.executable, "-m", "tools.vast", "--help"], cwd=ROOT, capture_output=True, text=True
    )
    assert r.returncode == 0 and "create" in r.stdout and "watch" in r.stdout


def test_search_uses_public_api_without_key(ctx, fake, capsys):
    set_offer(fake, offer_raw(id=111))
    assert main(["search", "--gpu", "4090", "--gpu", "5090", "--hours", "2"], ctx=ctx) == 0
    assert len(fake.urls) == 2 and all("bundles" in u for u in fake.urls)
    assert [c for c in fake.calls if c[0] == "vastai"] == []
    assert "111" in capsys.readouterr().out


def _queries(fake):
    import json
    import urllib.parse

    return [json.loads(urllib.parse.unquote(u.split("?q=", 1)[1])) for u in fake.urls]


def test_search_bandwidth_defaults_and_options(ctx, fake, capsys):
    set_offer(fake, offer_raw(id=111, inet_down=2000, inet_up=900))
    assert main(["search", "--gpu", "4090"], ctx=ctx) == 0
    (q,) = _queries(fake)
    assert q["inet_down"] == {"gte": 1000} and "inet_up" not in q  # 既定: 下り 1000Mbps 以上
    out = capsys.readouterr().out
    assert "down" in out and "dn$/TB" in out and "2000" in out

    fake.urls.clear()
    assert main(["search", "--gpu", "4090", "--min-down", "0", "--min-up", "500"], ctx=ctx) == 0
    (q,) = _queries(fake)
    assert "inet_down" not in q and q["inet_up"] == {"gte": 500}


def test_search_filters_slow_offers_locally_and_sorts_by_down(ctx, fake, capsys):
    fake.http["bundles"] = {
        "offers": [
            offer_raw(id=1, inet_down=1500),
            offer_raw(id=2, inet_down=300),  # サーバが条件を無視しても手元で落とす
            offer_raw(id=3, inet_down=8000),
        ]
    }
    assert main(["search", "--gpu", "4090", "--sort", "down", "--json"], ctx=ctx) == 0
    import json

    rows = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in rows] == [3, 1]
    assert rows[0]["inet_down"] == 8000 and rows[0]["inet_up"] == 900


def test_create_dry_run_shows_bandwidth(ctx, fake, capsys):
    set_offer(fake, offer_raw(id=111, inet_down=2345.6, inet_up=876.5))
    assert main(["create", "--offer", "111", "--exp-id", "exp1"], ctx=ctx) == 0
    out = capsys.readouterr().out
    assert "down 2346 Mbps" in out and "up 876 Mbps" in out
