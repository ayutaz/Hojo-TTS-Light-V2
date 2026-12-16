"""vastai CLI の薄いラッパー。キーは CLI 自身の保存先 (~/.config/vastai/vast_api_key) か
環境変数 VAST_API_KEY から CLI が読む。ここでは --api-key を決して渡さない。"""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass
from typing import Any

from tools.vast.config import PUBLIC_BUNDLES_URL
from tools.vast.redact import strip_secret_fields
from tools.vast.runner import CommandError, Runner


class VastError(RuntimeError):
    pass


@dataclass
class VastCLI:
    runner: Runner
    bin: str = "vastai"

    def _raw(self, *args: str, timeout: float = 120) -> Any:
        argv = [self.bin, *args, "--raw"]
        try:
            res = self.runner.run(argv, timeout=timeout)
        except CommandError as e:
            msg = str(e)
            if "401" in msg or "nauthorized" in msg:
                raise VastError(
                    "Vast API の認証に失敗しました (401)。`vastai set api-key` でキーを更新してください "
                    "(キーはこのツールでは表示・保存しません)。"
                ) from e
            raise VastError(msg) from e
        text = res.stdout.strip()
        if not text:
            return None
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise VastError(f"vastai の出力を JSON として読めません: {text[:200]}") from e
        return strip_secret_fields(data)

    # ---- 読み取り系 (課金なし) ----
    def search_public(self, query: dict[str, Any]) -> list[dict[str, Any]]:
        """認証不要の公開 API で offer を検索 (API キーが無効でも動く)。"""
        url = (
            PUBLIC_BUNDLES_URL
            + "?q="
            + urllib.parse.quote(json.dumps(query, separators=(",", ":")))
        )
        try:
            data = self.runner.get_json(url, timeout=60)
        except CommandError as e:
            raise VastError(f"公開 offer API の呼び出しに失敗: {e}") from e
        if isinstance(data, dict):
            data = data.get("offers", [])
        if not isinstance(data, list):
            return []
        return [row for row in data if isinstance(row, dict)]

    def offer_public(self, offer_id: int, storage_gb: float) -> dict[str, Any]:
        rows = self.search_public(
            # 公開 API は "id" では絞れず ask_contract_id で絞れる (2026-12-16 確認)
            {
                "ask_contract_id": {"eq": int(offer_id)},
                "type": "on-demand",
                "allocated_storage": float(storage_gb),
                "limit": 5,
            }
        )
        rows = [
            r
            for r in rows
            if int(r.get("id", -1)) == int(offer_id)
            and r.get("rentable", True)
            and not r.get("rented")
        ]
        if not rows:
            raise VastError(f"offer {offer_id} が見つかりません (既に借りられた可能性)")
        return rows[0]

    def search_offers(
        self, query: str, storage_gb: float, order: str = "dph_total", limit: int = 200
    ) -> list[dict[str, Any]]:
        data = self._raw(
            "search",
            "offers",
            query,
            "--storage",
            f"{storage_gb:g}",
            "-o",
            order,
            "--limit",
            str(limit),
        )
        return list(data or [])

    def show_instances(self) -> list[dict[str, Any]]:
        data = self._raw("show", "instances")
        if isinstance(data, dict):
            data = data.get("instances", [])
        return list(data or [])

    def show_instance(self, instance_id: int) -> dict[str, Any]:
        data = self._raw("show", "instance", str(instance_id))
        if isinstance(data, list):
            data = data[0] if data else {}
        if isinstance(data, dict) and "instances" in data and "id" not in data:
            data = data["instances"]
        if not data:
            raise VastError(f"インスタンス {instance_id} が見つかりません")
        return dict(data)

    def charges(self, start: str, end: str | None = None) -> list[dict[str, Any]]:
        """インスタンスの課金明細 (show invoices-v1 --charges) を全ページ取得。"""
        out: list[dict[str, Any]] = []
        token: str | None = None
        for _ in range(100):
            args = ["show", "invoices-v1", "--charges", "-ct", "instance", "-s", start, "-l", "100"]
            if end:
                args += ["-e", end]
            if token:
                args += ["-t", token]
            data = self._raw(*args) or {}
            out.extend(data.get("results", []))
            token = data.get("next_token")
            if not token:
                break
        return out

    # ---- 課金・破壊系 (呼び出し側で確認を済ませること) ----
    def create_instance(
        self,
        offer_id: int,
        *,
        image: str,
        disk_gb: float,
        label: str,
        onstart_cmd: str,
        env: str | None = None,
    ) -> int:
        args = [
            "create",
            "instance",
            str(offer_id),
            "--image",
            image,
            "--disk",
            f"{disk_gb:g}",
            "--label",
            label,
            "--ssh",
            "--direct",
            "--cancel-unavail",
            "--onstart-cmd",
            onstart_cmd,
        ]
        if env:
            args += ["--env", env]
        data = self._raw(*args, timeout=300) or {}
        if not data.get("success") or "new_contract" not in data:
            raise VastError(f"作成に失敗: {data}")
        return int(data["new_contract"])

    def stop_instance(self, instance_id: int) -> None:
        self.runner.run([self.bin, "stop", "instance", str(instance_id)])

    def destroy_instance(self, instance_id: int) -> None:
        # 確認はこのツール側で済ませているので CLI の対話確認は -y で省く
        self.runner.run([self.bin, "destroy", "instance", str(instance_id), "-y"])

    def label_instance(self, instance_id: int, label: str) -> None:
        self.runner.run([self.bin, "label", "instance", str(instance_id), label])
