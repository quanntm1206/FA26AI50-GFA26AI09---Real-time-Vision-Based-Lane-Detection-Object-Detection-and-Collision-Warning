import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';

/** Mock API (MSW) is on by default in `npm run dev`; set VITE_MOCK=0 to hit the real gateway. */
async function enableMocking(): Promise<void> {
  if (!import.meta.env.DEV || import.meta.env.VITE_MOCK === '0') return;
  try {
    const { worker } = await import('./mocks/browser');
    await worker.start({ onUnhandledFrame: 'bypass', quiet: true });
  } catch (e) {
    // e.g. service workers unavailable: render anyway; API calls will show their error states.
    console.warn('[mock] MSW failed to start', e);
  }
}

void enableMocking().then(() => {
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
});
