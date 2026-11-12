import type { DetObject } from '../api/types';
import { formatMeters, formatTtc } from '../lib/overlay';
import { LevelBadge } from './Status';

interface Props {
  objects: DetObject[];
  wrongIds: ReadonlySet<number>;
  onToggleWrong: (trackId: number) => void;
}

export function ObjectTable({ objects, wrongIds, onToggleWrong }: Props) {
  if (objects.length === 0) {
    return <p className="muted pad">Không có đối tượng nào trong khung hình này.</p>;
  }
  const sorted = [...objects].sort((a, b) => b.level - a.level || (a.z_m ?? Infinity) - (b.z_m ?? Infinity));
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Lớp</th>
            <th className="num">Tin cậy</th>
            <th className="num">Khoảng cách</th>
            <th className="num">TTC</th>
            <th>Mức</th>
            <th>Trong làn</th>
            <th>Sai</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((o) => (
            <tr key={o.track_id} className={wrongIds.has(o.track_id) ? 'row-wrong' : undefined}>
              <td className="mono">#{o.track_id}</td>
              <td>{o.cls}</td>
              <td className="num mono">{(o.conf * 100).toFixed(0)}%</td>
              <td className="num mono">{formatMeters(o.z_m)}</td>
              <td className="num mono">{formatTtc(o.ttc_s)}</td>
              <td>
                <LevelBadge level={o.level} />
              </td>
              <td>{o.in_path ? 'Có' : 'Không'}</td>
              <td>
                <input
                  type="checkbox"
                  checked={wrongIds.has(o.track_id)}
                  onChange={() => onToggleWrong(o.track_id)}
                  aria-label={`Đánh dấu đối tượng #${o.track_id} là sai`}
                />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
