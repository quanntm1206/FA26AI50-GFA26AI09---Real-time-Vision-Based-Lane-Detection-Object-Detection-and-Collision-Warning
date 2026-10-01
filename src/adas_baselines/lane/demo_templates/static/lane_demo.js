const form = document.querySelector('#upload-form');
const input = document.querySelector('#video-file');
const selected = document.querySelector('#file-selected');
const statusText = document.querySelector('#status-text');
const progress = document.querySelector('#progress-fill');
const button = document.querySelector('#submit-button');
const downloads = document.querySelector('#downloads');
const video = document.querySelector('#result-video');
const empty = document.querySelector('#screen-empty');
const domain = document.querySelector('#domain-block');
const provenance = document.querySelector('#provenance-block');
const observation = document.querySelector('#observation-block');
const token = document.querySelector('meta[name="demo-token"]').content;
const recentRuns = document.querySelector('#recent-runs');
const errorMessages = {
  INVALID_TOKEN: 'Phiên tải lên không hợp lệ. Tải lại trang rồi thử lại.',
  VIDEO_REQUIRED: 'Vui lòng chọn một video.',
  UNSUPPORTED_VIDEO_TYPE: 'Định dạng video chưa được hỗ trợ.',
  INVALID_VIDEO: 'Video không đọc được, bị hỏng hoặc vượt giới hạn.',
  UPLOAD_TOO_LARGE: 'Tệp vượt giới hạn tải lên.',
  DEMO_BUSY: 'Máy đang xử lý video khác. Vui lòng đợi rồi thử lại.',
  DISK_SPACE_LOW: 'Dung lượng trống không đủ cho video và artifact. Hãy chọn ổ đĩa khác hoặc giải phóng dung lượng.',
  ARTIFACT_STORAGE_UNAVAILABLE: 'Không ghi được artifact vào ổ đĩa. Kiểm tra quyền và dung lượng rồi thử lại.',
  VIDEO_PROBE_FAILED: 'Không kiểm tra được video do lỗi hệ thống. Không có kết quả được xác nhận.'
};
function state(message, kind, amount) {
  statusText.textContent = message;
  statusText.className = kind ? `status-${kind}` : '';
  progress.style.width = `${amount}%`;
}
async function refreshRecent() {
  try {
    const response = await fetch('/api/jobs');
    if (!response.ok) throw new Error('status unavailable');
    const jobs = (await response.json()).jobs.slice(0, 10);
    recentRuns.replaceChildren();
    if (!jobs.length) {
      const item = document.createElement('li'); item.textContent = 'Chưa có phiên trước.';
      recentRuns.append(item); return;
    }
    for (const job of jobs) {
      const item = document.createElement('li');
      const label = document.createElement('span');
      label.textContent = `${job.job_id.slice(0, 8)} · ${job.status} · ${job.processed_frames || 0} frame`;
      item.append(label);
      if (job.status === 'complete') {
        const link = document.createElement('a');
        link.href = `/api/jobs/${job.job_id}/preview`;
        link.textContent = 'Xem WebM';
        item.append(link);
      }
      recentRuns.append(item);
    }
  } catch (_) {
    recentRuns.replaceChildren();
    const item = document.createElement('li');
    item.textContent = 'Không đọc được lịch sử phiên; chạy preflight rồi tải lại.';
    recentRuns.append(item);
  }
}
refreshRecent();
input.addEventListener('change', () => {
  selected.textContent = input.files.length ? `${input.files[0].name} · ${(input.files[0].size / 1048576).toFixed(1)} MB` : 'Chưa chọn tệp';
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  if (!input.files.length) return;
  if (input.files[0].size > Number(form.dataset.maxBytes)) {
    state('Tệp vượt giới hạn tải lên. Hãy chọn video ngắn hơn.', 'error', 0);
    return;
  }
  button.disabled = true;
  downloads.hidden = true;
  domain.hidden = true;
  provenance.hidden = true;
  observation.hidden = true;
  video.pause(); video.removeAttribute('src'); video.hidden = true; empty.hidden = false;
  state('Đang tải tệp lên localhost…', 'working', 12);
  try {
    const payload = new FormData(); payload.append('video', input.files[0]);
    const response = await fetch('/api/jobs', {method:'POST', headers:{'X-Demo-Token':token}, body:payload});
    const body = await response.json();
    if (!response.ok) throw new Error(errorMessages[body.error] || body.detail || body.error || `HTTP ${response.status}`);
    state('Đang xử lý từng khung hình; không tái sử dụng dự đoán cũ…', 'working', 45);
    const id = body.job_id;
    while (true) {
      await new Promise(resolve => setTimeout(resolve, 900));
      const statusResponse = await fetch(`/api/jobs/${id}`);
      if (!statusResponse.ok) throw new Error(`Không đọc được trạng thái (${statusResponse.status}).`);
      const job = await statusResponse.json();
      if (job.status === 'processing') continue;
      if (job.status !== 'complete') throw new Error(job.error || 'Xử lý chưa hoàn tất. Không có video hợp lệ để tải.');
      video.src = `/api/jobs/${id}/preview`; video.hidden = false; empty.hidden = true;
      document.querySelector('#preview-link').href = `/api/jobs/${id}/preview`;
      document.querySelector('#video-link').href = `/api/jobs/${id}/video`;
      document.querySelector('#manifest-link').href = `/api/jobs/${id}/manifest`;
      document.querySelector('#records-link').href = `/api/jobs/${id}/records`;
      downloads.hidden = false;
      domain.hidden = false;
      domain.textContent = job.input_domain.status === 'CULANE_ASPECT_COMPATIBLE'
        ? 'Khung hình gần tỉ lệ CULane; đây không phải xác thực accuracy trên đường thật.'
        : 'Tỉ lệ khung hình khác CULane: hình học/độ chính xác trên loại video này chưa được xác thực.';
      provenance.hidden = false;
      provenance.textContent = `SOURCE SHA-256 ${job.source_sha256} · MODEL SHA-256 ${job.model_sha256}`;
      observation.hidden = false;
      const observed = job.lane_observation;
      const presence = observed && Number.isInteger(observed.frames_with_lane_geometry)
        ? `Model xuất hình học lane ở ${observed.frames_with_lane_geometry}/${job.processed_frames} frame (${(100 * observed.fraction_with_lane_geometry).toFixed(1)}%); ${observed.frames_without_lane_geometry} frame không có lane. Đây không phải accuracy.`
        : 'Phiên cũ không ghi số frame có lane; không suy diễn coverage.';
      observation.textContent = `${presence} Trạng thái xe: UNKNOWN. Frame không có lane ghi lanes=null và NO_LANE_OBSERVED; không giữ dự đoán cũ.`;
      state(`Hoàn tất ${job.processed_frames} khung hình. Chỉ hiển thị vạch nhìn thấy; lấn làn chưa xác minh.`, '', 100);
      refreshRecent();
      break;
    }
  } catch (error) {
    state(`Lỗi: ${error.message}`, 'error', 0);
  } finally {
    button.disabled = false;
  }
});
