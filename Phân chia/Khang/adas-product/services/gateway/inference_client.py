"""HTTP client for the inference service. Timeouts / connection errors / 5xx -> InferenceUnavailable (gateway 503);
4xx -> InferenceRejected (the request itself is bad, e.g. an undecodable image)."""

from __future__ import annotations

import httpx


class InferenceUnavailable(Exception):
    pass


class InferenceRejected(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class InferenceClient:
    def __init__(self, base_url: str, timeout_s: float, job_timeout_s: float,
                 transport: httpx.BaseTransport | None = None):
        self.http = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport)
        self.job_timeout_s = job_timeout_s

    def _call(self, method: str, url: str, **kw) -> httpx.Response:
        try:
            r = self.http.request(method, url, **kw)
        except httpx.TimeoutException as e:
            raise InferenceUnavailable("inference timeout") from e
        except httpx.HTTPError as e:
            raise InferenceUnavailable(f"inference unreachable: {type(e).__name__}") from e
        if r.status_code >= 500:
            raise InferenceUnavailable(f"inference error {r.status_code}: {_detail(r)}")
        if r.status_code >= 400:
            raise InferenceRejected(r.status_code, _detail(r))
        return r

    def frame(self, data: bytes, session_id: str | None = None) -> dict:
        params = {"session_id": session_id} if session_id else None
        return self._call("POST", "/infer/frame", content=data, params=params,
                          headers={"content-type": "application/octet-stream"}).json()

    def video(self, job_id: str, path: str, out_dir: str, camera=None) -> dict:
        body = {"job_id": job_id, "path": path, "out_dir": out_dir, "camera": camera}
        return self._call("POST", "/infer/video", json=body, timeout=self.job_timeout_s).json()

    def progress(self, job_id: str) -> dict | None:
        try:
            return self._call("GET", f"/infer/progress/{job_id}").json()
        except (InferenceUnavailable, InferenceRejected):
            return None

    def healthz(self) -> dict:
        return self._call("GET", "/healthz", timeout=3.0).json()

    def close(self) -> None:
        self.http.close()


def _detail(r: httpx.Response) -> str:
    try:
        return str(r.json().get("detail", r.text))[:300]
    except Exception:  # noqa: BLE001
        return r.text[:300]
