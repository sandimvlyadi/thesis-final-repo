"""User-facing text of the expert validation pages (Indonesian). Code and comments elsewhere stay in English."""

from __future__ import annotations

PAGE_TITLE = 'Validasi Ahli'
NOT_READY = (
    'File validasi belum lengkap di `{d}`. Jalankan `scripts/make_priority_list.py` dan '
    '`scripts/make_model_outputs.py` lebih dulu.'
)
NO_LOGIN = 'Login belum tersedia. Untuk uji coba lokal, atur `THESIS_APP_DEV_USER` di environment.'
DEV_USER_NOTE = 'Mode uji coba lokal: akun `{u}` (superadmin). Data akun ini tidak dihitung dalam analisis.'

# joints: dataset code -> name, in the order they are scored (fingers distal to proximal, then the wrist)
JOINT_NAMES = {
    'IP': 'IP ibu jari',
    'PIP-I': 'PIP jari telunjuk',
    'PIP-M': 'PIP jari tengah',
    'PIP-R': 'PIP jari manis',
    'PIP-S': 'PIP jari kelingking',
    'MCP-T': 'MCP ibu jari',
    'MCP-I': 'MCP jari telunjuk',
    'MCP-M': 'MCP jari tengah',
    'MCP-R': 'MCP jari manis',
    'MCP-S': 'MCP jari kelingking',
    'CMC-T': 'CMC ibu jari',
    'Tm': 'Trapezium',
    'S': 'Skafoid',
    'L': 'Lunatum',
    'R': 'Radius distal',
    'U': 'Ulna distal',
}

# list of hands
LIST_TITLE = 'Daftar pasien'
LIST_CLICK = 'Klik baris untuk membuka tangan.'
TIER_DONE = '{done} / {total}'
TIER_PROGRESS = 'tangan selesai'
IN_PROGRESS = ' · {n} sedang dikerjakan'
FILTER = 'Tampilkan'
FILTERS = {'all': 'Semua', 'P1': 'Prioritas 1', 'P2': 'Prioritas 2', 'other': 'Lainnya'}
TIER_NAMES = {'P1': 'Prioritas 1', 'P2': 'Prioritas 2', 'other': 'Lainnya', 'practice': 'Latihan'}
COL_TIER = 'Prioritas'
COL_PATIENT = 'Pasien'
COL_VISIT = 'Kunjungan'
COL_SIDE = 'Tangan'
COL_STATUS = 'Status'
SIDES = {'L': 'Kiri', 'R': 'Kanan'}
STATUS = {
    None: 'Belum dibuka',
    'phase1': 'Sedang dikerjakan · fase 1',
    'phase2': 'Sedang dikerjakan · fase 2',
    'done': 'Selesai',
}

# one hand, phase 1
BACK = 'Daftar pasien'
HAND_TITLE = 'Pasien {p}'
PHASE1 = 'Fase 1 · Penilaian buta'
PHASE1_INTRO = 'Klik sendi pada radiograf, lalu beri skor erosi. Skor masih bisa diubah sampai penilaian buta dikirim.'
LEGEND1 = (('neutral', 'belum dinilai'), ('green', 'sudah dinilai'), ('red', 'sedang dibuka'))
JOINT_OF = 'Sendi {i} dari {n}'
SCORE = 'Skor erosi'
UNGRADABLE = 'Tidak dapat dinilai'
CONFIDENCE = 'Keyakinan (opsional)'
CONFIDENCE_NAMES = {'rendah': 'Rendah', 'sedang': 'Sedang', 'tinggi': 'Tinggi'}
PREV = 'Sebelumnya'
NEXT = 'Berikutnya'
PROGRESS = '{n} dari {total} sendi dinilai'
SUBMIT = 'Kirim penilaian buta'
SUBMIT_HELP = 'Aktif setelah ke-16 sendi dinilai.'
CONFIRM_TITLE = 'Kirim penilaian buta?'
CONFIRM_TEXT = (
    'Setelah dikirim, skor fase 1 untuk ke-16 sendi terkunci dan tidak bisa diubah lagi. Keluaran model baru '
    'ditampilkan sesudahnya.'
)
CONFIRM_YES = 'Ya, kirim'
CONFIRM_NO = 'Batal'

# one hand, phase 2
PHASE2 = 'Fase 2 · Tinjauan dengan model'
PHASE2_INTRO = (
    'Skor buta Anda sudah terkunci. Untuk sendi bertanda ≠ (berbeda dari grade model), pilih tetap atau revisi, '
    'lalu nilai rentang dan CAM. Sendi lain boleh ditinjau dengan cara yang sama, tetapi tidak wajib.'
)
LEGEND2 = (('blue', 'model yakin'), ('yellow', 'perlu dicek'), ('red', 'sedang dibuka'))
LEGEND2_MARKS = (('≠', 'berbeda dari model'), ('✓', 'lengkap'))
BLIND = 'Skor buta Anda'
LOCKED = 'terkunci'
NOT_GRADED = 'tidak dapat dinilai'
MODEL_GRADE = 'Grade model'
MODEL_RANGE = 'Rentang model'
FLAG_BADGE = {'blue': 'Biru · model yakin', 'yellow': 'Kuning · perlu dicek'}
DIFFERS = '≠ Berbeda dari model'
SAME = '= Sama dengan model'
RANGE_OF = 'rentang {r}'
PROBS = 'Probabilitas model per grade'
NO_GRADE4 = 'tidak ada di model'
NO_GRADE4_HELP = 'Model tidak punya grade 4 karena grade ini tidak ada di data latih.'
MARK_MODEL = 'model'
MARK_YOU = 'Anda'
REQUIRED = '(wajib)'
OPTIONAL = '(opsional)'
DECISION = 'Keputusan {r}'
KEEP = 'Tetap {s}'
REVISE = 'Revisi'
REVISED = 'Skor revisi'
RANGE_OK = 'Rentang model masuk akal secara klinis? {r}'
YES_NO = {True: 'Ya', False: 'Tidak'}
CAM_RATING = 'CAM menyorot area yang relevan? {r}'
CAM_SCALE = '1 = sama sekali tidak relevan, 5 = sangat relevan.'
CAM_LABEL = 'CAM grade {g}'
PROGRESS2 = '{n} dari {total} sendi berbeda sudah lengkap'
NOTE = 'Catatan untuk tangan ini (opsional)'
FINISH = 'Tandai selesai'
FINISH_HELP = 'Aktif setelah semua sendi yang berbeda dari model sudah lengkap.'
FINISH_TITLE = 'Tandai tangan ini selesai?'
FINISH_TEXT = 'Setelah ditandai selesai, jawaban fase 2 untuk tangan ini tidak bisa diubah lagi.'
FINISH_YES = 'Ya, selesai'
DONE = 'Tangan ini sudah selesai dinilai. Terima kasih.'
COL_JOINT = 'Sendi'
COL_BLIND = 'Skor buta'
COL_MODEL = 'Grade model'
COL_RANGE = 'Rentang'
COL_DECISION = 'Keputusan'
COL_FINAL = 'Skor akhir'
DECISION_NAMES = {None: '–', 'keep': 'Tetap', 'revise': 'Revisi'}

# first-use guide: one tour per phase, shown once per account and on demand
GUIDE = 'Panduan'
GUIDE_HELP = 'Putar ulang panduan singkat layar ini.'
GUIDE_BUTTONS = {'prev': 'Sebelumnya', 'next': 'Berikutnya', 'done': 'Selesai', 'skip': 'Lewati'}
TOUR1 = (
    (
        'tour_hand',
        'Radiograf dan kotak sendi',
        'Setiap kotak adalah satu sendi. Klik kotak untuk membuka sendinya. Warna kotak menunjukkan statusnya: '
        'abu-abu belum dinilai, hijau sudah dinilai (angkanya skor Anda), merah sendi yang sedang dibuka.',
    ),
    (
        'tour_roi',
        'Pengaturan tampilan',
        'ROI sendi yang sedang dibuka. Perbesar dengan slider zoom atau scroll, geser dengan menarik gambar, atur '
        'kecerahan dan kontras. Semua ini hanya mengubah tampilan, bukan citranya. "Reset tampilan" mengembalikan '
        'semuanya.',
    ),
    (
        'tour_score',
        'Skoring',
        'Pilih skor erosi 0–5, atau centang "Tidak dapat dinilai". Keyakinan boleh dikosongkan. "Berikutnya" '
        'membuka sendi berikutnya yang belum dinilai. Definisi grade ada di bagian paling bawah panel ini.',
    ),
    (
        'tour_submit',
        'Kirim penilaian buta',
        'Tombol ini aktif setelah ke-16 sendi dinilai. Setelah dikirim, skor fase 1 terkunci, lalu fase 2 '
        'menampilkan keluaran model.',
    ),
)
TOUR2 = (
    (
        'tour_hand',
        'Warna dari model',
        'Bingkai biru: model yakin, rentangnya satu grade. Kuning: perlu dicek, rentangnya lebih dari satu grade. '
        'Angka adalah skor buta Anda, ≠ menandai sendi yang berbeda dari model, ✓ jawaban yang sudah lengkap.',
    ),
    (
        'tour_model',
        'Skor Anda dan model',
        'Skor buta Anda (terkunci) di samping grade dan rentang model. Rentang adalah grade yang masih mungkin menurut '
        'model, dengan cakupan 90%.',
    ),
    (
        'tour_roi',
        'CAM dan probabilitas',
        'Nyalakan CAM lewat kotak centang: bagian ROI yang paling menaikkan skor model untuk grade tersebut (biru '
        'rendah, merah tinggi). Grafik di bawahnya menunjukkan probabilitas model per grade; bar berwarna = di dalam '
        'rentang.',
    ),
    (
        'tour_review',
        'Tinjauan',
        'Untuk sendi bertanda ≠, ketiga pertanyaan ini wajib: tetap atau revisi skor, apakah rentangnya masuk akal, '
        'dan seberapa relevan CAM-nya. Untuk sendi lain boleh diisi, tidak wajib.',
    ),
    (
        'tour_submit',
        'Selesai',
        'Tombol ini aktif setelah semua sendi bertanda ≠ lengkap. Setelah ditandai selesai, jawaban fase 2 terkunci.',
    ),
)

# SvdH erosion grades (to be checked against the scoring reference before the protocol is locked)
GRADES_TITLE = 'Definisi grade erosi SvdH'
GRADES_TEXT = """\
| Skor | Definisi |
|---|---|
| 0 | Tidak ada erosi |
| 1 | Erosi diskret (kecil) |
| 2 | Erosi lebih besar, sesuai luas permukaan sendi yang terlibat |
| 3 | Erosi lebih besar lagi, sesuai luas permukaan sendi yang terlibat |
| 4 | Erosi melewati pertengahan tulang |
| 5 | Kolaps total tulang |

Skor 2 dan 3 dibedakan menurut luas permukaan sendi yang tererosi.
"""
