import { useEffect, useState } from 'react';
import { BrowserRouter, Link, NavLink, Route, Routes } from 'react-router-dom';
import { getHealth } from './api/client';
import { EmptyState } from './components/Status';
import { HistoryPage } from './pages/HistoryPage';
import { ResultPage } from './pages/ResultPage';
import { UploadPage } from './pages/UploadPage';

/** How often the header polls /healthz (ms). */
const HEALTH_POLL_MS = 15_000;

function Health() {
  const [ok, setOk] = useState<boolean | null>(null);
  useEffect(() => {
    let alive = true;
    const check = () => getHealth().then((v) => alive && setOk(v));
    void check();
    const t = setInterval(check, HEALTH_POLL_MS);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);
  const label = ok === null ? 'Đang kiểm tra' : ok ? 'Gateway hoạt động' : 'Mất kết nối gateway';
  return (
    <span className={`health ${ok === null ? '' : ok ? 'up' : 'down'}`} title={label}>
      <span className="dot" aria-hidden="true" />
      <span className="health-text">{label}</span>
    </span>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <header className="topbar">
        <Link to="/" className="brand">
          <span className="brand-mark" aria-hidden="true" />
          ADAS Vision
        </Link>
        <nav aria-label="Điều hướng chính">
          <NavLink to="/" end>Tải lên</NavLink>
          <NavLink to="/history">Lịch sử</NavLink>
        </nav>
        <Health />
      </header>
      <main>
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/result/:kind/:id" element={<ResultPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route
            path="*"
            element={
              <section className="page narrow">
                <EmptyState title="Không tìm thấy trang" action={<Link to="/" className="btn primary">Về trang chủ</Link>} />
              </section>
            }
          />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
