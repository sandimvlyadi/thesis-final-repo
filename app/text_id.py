"""User-facing text (Indonesian). Code and comments elsewhere stay in English."""

from __future__ import annotations

APP_TITLE = 'Simulasi'
ATTRIBUTION = (
    'Citra: RAM-H1200 v1 (CC BY-NC-SA 4.0), hanya untuk riset non-komersial. '
    '[Sumber dataset](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1).'
)

# sidebar
SB_MODEL = 'Model'
SB_SEED = 'Seed'
SB_SPLIT = 'Data Split'
SB_PATIENT = 'Pasien'
SB_VISIT = 'Kunjungan'
SB_SIDE = 'Tangan'
SB_JOINT = 'Sendi'
SB_TOC = 'Daftar Langkah'
SPLITS = {'test': 'Test', 'val': 'Validation'}
SIDES = {'L': 'Kiri (L)', 'R': 'Kanan (R)'}
NO_RUNS = 'Tidak ada run yang sudah selesai calibration di folder runs.'
NO_DATA = 'Dataset RAM-H1200 tidak ditemukan. Atur RAM_H1200_ROOT di .env.'
REUSES_WEIGHTS = 'Run ini memakai weight dan logit dari `{src}`, dengan calibration sendiri.'

STEPS = [
    ('langkah-1', '1 · Gambar'),
    ('langkah-2', '2 · Resize & Augmentation'),
    ('langkah-3', '3 · Tensor Input'),
    ('langkah-4', '4 · First Convolution (conv1)'),
    ('langkah-5', '5 · BatchNorm dan ReLU'),
    ('langkah-6', '6 · Max Pooling'),
    ('langkah-7', '7 · Residual Stage (layer1–layer4)'),
    ('langkah-8', '8 · Global Average Pooling'),
    ('langkah-9', '9 · Linear Layer'),
    ('langkah-10', '10 · Temperature Scaling'),
    ('langkah-11', '11 · Conformal Range'),
    ('langkah-12', '12 · Hasil Akhir'),
]
STEP_PENDING = 'menyusul'

# step 1
S1_TITLE = 'Langkah 1 · {f}'
S1_HINT = 'Klik kotak sendi untuk memilih sendi lain. Kotak merah adalah sendi yang sedang disimulasikan.'
S1_NO_HAND = 'Radiograf tangan utuh untuk kasus ini tidak ditemukan.'
S1_ROI = '{f} ({w}×{h} piksel)'
S1_STATS = 'Statistik intensity'
S1_HIST = 'Histogram intensity (0 = hitam, 255 = putih)'

LBL_MIN = 'Minimum'
LBL_MAX = 'Maximum'
LBL_MEAN = 'Mean'
LBL_STD = 'Standard deviation'
AX_PIXEL_VALUE = 'Nilai piksel'
AX_PIXEL_COUNT = 'Jumlah piksel'
PICK_IMG_HINT = 'Arahkan kursor untuk melihat nilai piksel; klik untuk memilih posisi.'
POS_RESET = 'Kembali ke tengah'

# step 2
S2_TITLE = 'Langkah 2 · Resize & Augmentation'
S21_TITLE = '2.1 · Resize'
S22_TITLE = '2.2 · Augmentation'
S2_SRC_SHORT = 'asli'
S2_SRC_IMG = 'ROI asli ({w}×{h})'
S2_OUT_IMG = 'Hasil resize ({s}×{s})'
S2_CLAMPED = (
    'Piksel ini di tepi gambar: koordinat sumbernya keluar dari ROI, jadi seluruh weight diberikan ke piksel tepi '
    '(aturan tepi OpenCV).'
)

# step 2.2 augmentation
AUG_NONE = (
    'Run ini dilatih tanpa augmentation (preset `{name}`): gambar hasil resize langsung menjadi tensor, saat training '
    'maupun prediksi.'
)

# step 3
S3_TITLE = 'Langkah 3 · Tensor Input'
S3_IMG = 'Gambar hasil resize'
S3_U8 = 'Nilai piksel (0–255)'
S3_F32 = 'Nilai tensor (÷ 255)'
S3_STATS = 'Statistik tensor'

S2_AREA_SRC = 'Gambar asli (sekitar titik)'
S2_AREA_OUT = 'Gambar hasil (sekitar piksel terpilih)'
S2_FORMULA = 'Rumus lengkap: piksel (x = {x}, y = {y})'
S2_W_PIXEL = 'Piksel asli (x, y)'
S2_W_VALUE = 'Nilai'
S2_W_WEIGHT = 'Weight = weight kolom × weight baris'
S2_W_PART = 'Nilai × weight'
S2_W_TOTAL = 'Jumlah'
LG2_XY = 'piksel yang dipilih di gambar hasil resize ({s}×{s}): ({x}, {y})'
LG2_WH_SRC = 'lebar dan tinggi ROI asli: {w} × {h}'
LG2_WH_OUT = 'lebar dan tinggi gambar hasil: {s} × {s} (input size model)'
LG2_HALF = 'pergeseran ke tengah piksel: posisi piksel dihitung dari titik tengahnya, bukan dari sudutnya'
LG2_SRC = 'titik yang sesuai di ROI asli; biasanya jatuh di antara piksel'
LG2_NEIGH = 'kolom dan baris piksel asli di sekitar titik itu (⌊ ⌋ = dibulatkan ke bawah)'
LG2_A = 'jarak titik dari kolom x₀ dan baris y₀ (0 sampai 1); makin dekat ke suatu piksel, makin besar weight-nya'
LG2_I = 'nilai piksel ROI asli (0–255), tabel Gambar asli'
LG2_I_OUT = 'nilai piksel gambar hasil resize'
S2_RESULT = 'Hasilnya {r}, dibulatkan menjadi **{v}**.'
S2_AXIS_WEIGHTS = (
    '**x = {f}**\n'
    '- Kolom {s0}: 1 − {a} = **{w0}**\n'
    '- Kolom {s1}: **{a}**\n\n'
    '**y = {g}**\n'
    '- Baris {t0}: 1 − {b} = **{v0}**\n'
    '- Baris {t1}: **{b}**'
)
S2_GENERAL_TEX = (
    r'\begin{aligned}'
    r'x_\text{asli} &= (x + 0{,}5)\cdot\tfrac{W_\text{asli}}{W_\text{hasil}} - 0{,}5'
    r'&\quad y_\text{asli} &= (y + 0{,}5)\cdot\tfrac{H_\text{asli}}{H_\text{hasil}} - 0{,}5\\'
    r'x_0 &= \lfloor x_\text{asli} \rfloor,\; x_1 = x_0 + 1'
    r'&\quad y_0 &= \lfloor y_\text{asli} \rfloor,\; y_1 = y_0 + 1\\'
    r'a_x &= x_\text{asli} - x_0 &\quad a_y &= y_\text{asli} - y_0'
    r'\end{aligned}'
    r'\\[6pt]'
    r'\begin{aligned}'
    r"I'(x, y) = {}&(1-a_x)(1-a_y)\,I(x_0, y_0) + a_x(1-a_y)\,I(x_1, y_0)\\"
    r'+ {}&(1-a_x)\,a_y\,I(x_0, y_1) + a_x\,a_y\,I(x_1, y_1)'
    r'\end{aligned}'
)
AUG_ORIGINAL = 'Asli (tanpa augmentation)'
AUG_NOTHING = 'Tidak ada transformasi yang terpilih'
AUG_REROLL = 'Contoh lain'
AUG_DO = {
    'ShiftScaleRotate': 'Rotate {rot}°, scale ×{scale}, shift {dx}, {dy} piksel',
    'RandomBrightnessContrast': 'Contrast ×{alpha}, brightness {beta}',
    'RandomGamma': 'Gamma {gamma}',
    'GaussianBlur': 'Gaussian blur σ = {sigma}',
}
AUG_BLUR_NONE = 'Gaussian blur σ < 0,29 (terlalu kecil, gambar tidak berubah)'
AUG_EXAMPLE = 'Contoh augmentation'

# steps 4-8 (inside the network)
NET_NO_WEIGHTS = 'Run ini tidak menyimpan weight model, jadi langkah di dalam network tidak bisa ditampilkan.'
NET_RUNNING = 'Menjalankan model…'
NET_CHANNEL = 'Channel (dari {n})'
SIZE_TITLE = 'Rumus ukuran output'
SIZE_RESULT = 'Output berukuran **{n}×{n}**.'
LEGEND = 'Keterangan:'
POS_FROM_INPUT = 'Posisi di feature map, dari piksel yang dipilih di tensor input:'
LG_XY_IN = 'piksel yang dipilih di tensor input (Langkah 3): ({x}, {y})'
LG_J = 'jarak antar posisi feature map, diukur dalam piksel input: {j} ({why})'
LG_J_STEM = 'stride conv1'
LG_J_PROD = 'hasil kali semua stride sampai sini: {expr}'
LG_CLAMP = 'hasil di luar feature map dibatasi ke posisi terakhir ({last})'
LG_C = 'channel yang dipilih: {c}'
LG_W_IN = 'ukuran input: {w}'
LG_K = 'kernel size: {k}'
LG_S = 'stride: {s}'
LG_P = 'padding: {p}'
LG_FLOOR = 'dibulatkan ke bawah'
CH_NOTE_STEM = (
    'conv1 punya {n} filter, jadi ada {n} channel. Default: channel dengan mean tertinggi setelah BatchNorm + ReLU.'
)
CH_NOTE_BLOCK = 'Block ini punya {n} channel. Default: channel dengan mean tertinggi di block output.'
CH_NOTE_GAP = 'layer4 punya {n} channel. Default: channel dengan GAP tertinggi.'
PICK_MAP_HINT = 'Arahkan kursor untuk melihat nilai; klik untuk memilih posisi.'
MAP_SCALE = (
    'Warna gambar: setiap map diskalakan sendiri, hitam = nilai terkecil dan putih = nilai terbesar map itu '
    '({maps}). Terang dan gelap hanya bisa dibandingkan di dalam satu map; nilai sebenarnya ada di tabel.'
)
MAP_RANGE = '{name}: {lo} … {hi}'
MAP_IN = 'input channel {c}'
MAP_OUT = 'output channel {c}'
MAP_GAP = '{n} nilai GAP'
MAP_RAW_IN = 'input: piksel 0–255 apa adanya, tidak diskalakan'

# step 4
S4_TITLE = 'Langkah 4 · First Convolution (conv1)'
S4_FORMULA = 'Rumus lengkap: posisi (x = {x}, y = {y}), channel {c}'
S4_ROWS = 'Jumlahkan kolom Σ dari tabel input × weight:'
S4_RESULT = 'Jumlah {n} hasil kali = **{z}**, yaitu nilai feature map channel {c} pada posisi ini.'
S4_NO_BIAS = 'conv1 tidak memakai bias.'
SUBST = 'Substitusi:'
LG_XY = 'posisi di feature map: ({x}, {y})'
LG4_Z = 'nilai feature map channel c di posisi (x, y), yaitu yang dihitung di sini'
LG4_UV = 'baris (u) dan kolom (v) di dalam window, dari 0 sampai K − 1 = {k1}'
LG4_W = 'filter weight channel c hasil training, tersimpan di checkpoint model (tabel Filter weight)'
LG4_IN = 'nilai tensor input dari Langkah 3 (tabel Input window); di luar gambar bernilai 0 (padding)'
LG4_B = 'bias channel c hasil training: {b}'
PLAYER = {  # buttons and status line of every animated step (4, 6, 7, 8)
    'where': 'output (x = {x}, y = {y}) · posisi {n} dari {total}',
    'speed': 'Kecepatan',
    'perSecond': '{n} posisi/detik',
    'first': 'Ke posisi pertama',
    'back': 'Mundur satu posisi',
    'next': 'Maju satu posisi',
    'play': 'Mulai animasi',
    'pause': 'Pause animasi',
    'playLabel': '▶ Start',
    'pauseLabel': '⏸ Pause',
}
# In the animated steps, {UPPER} names are filled in by Python and {lower} names by the browser at each position.
S4_PLAYER = {
    'aria': 'Animasi conv1: input window 7×7 bergeser di atas tensor input, dikalikan filter, dijumlahkan menjadi satu '
    'nilai feature map.',
    'inTitle': 'Tensor input 1 × {S} × {S}',
    'inSub': 'abu-abu kebiruan = padding {P} piksel → {PS} × {PS}',
    'midTitle': 'Filter weight channel {C} ({K} × {K})',
    'outTitle': 'Output {NCH} × {O} × {O}',
    'outSub': '{NCH} channel ditumpuk; di depan: channel {C}',
    'window': 'Input window {k}×{k}',
    'filter': 'Filter weight, channel {c}',
    'rowSums': 'Σ tiap baris u (input × weight)',
    'sum': 'Jumlahkan kolom Σ: z{c}(x = {x}, y = {y})',
}
S6_PLAYER = {
    'aria': 'Animasi max pooling: window 3×3 bergeser di atas feature map, nilai terbesar menjadi output.',
    'inTitle': 'Input {NCH} × {S} × {S} (output Langkah 5)',
    'inSub': 'di depan: channel {C}; abu-abu kebiruan = padding {P}, tidak ikut dihitung',
    'midTitle': 'Nilai terbesar di window {K} × {K}',
    'midText': 'max',
    'outTitle': 'Output {NCH} × {O} × {O}',
    'outSub': '{NCH} channel ditumpuk; di depan: channel {C}',
    'window': 'Window {k}×{k}, channel {c} (kuning = terbesar)',
    'sumMax': 'output{c}(x = {x}, y = {y})',
}
S7_PLAYER = {
    'aria': 'Animasi conv 3×3 di residual block: window 3×3 menembus semua channel input, dikalikan filter, '
    'dijumlahkan menjadi satu nilai.',
    'inTitle': 'Input conv {AB}: {NIN} × {S} × {S}',
    'inSub': '{SRC}',
    'inSub2': 'di depan: channel input {F} (kontribusi terbesar di posisi awal)',
    'midTitle': 'Filter weight channel {C} ({NIN} × {K} × {K})',
    'outTitle': 'Output {NCH} × {O} × {O}',
    'outSub': 'di depan: channel {C} ({AFTER})',
    'contrib': 'Kontribusi per channel input ({n} terbesar)',
    'rest': 'lainnya ({n})',
    'total': 'Σ semua',
    'window': 'Window channel input {c} ({k}×{k})',
    'filterFront': 'Weight channel {c} untuk input {f}',
    'chain': 'Lanjutan di posisi ini',
    'chainHead': 'nilai',
    'sum': 'z{c}(x = {x}, y = {y}) = Σ {n} channel',
}
S8_PLAYER = {
    'aria': 'Animasi global average pooling: semua sel feature map dijumlahkan satu per satu lalu dibagi jumlah sel.',
    'inTitle': 'Input {NCH} × {S} × {S} (output layer4)',
    'inSub': 'di depan: channel {C}',
    'midTitle': 'Rata-rata {N} sel',
    'midText': 'Σ ÷ {N}',
    'outTitle': 'Output {NCH} × 1 × 1',
    'outSub': 'di depan: channel {C}',
    'map': 'Feature map channel {c} (biru = sudah dijumlahkan)',
    'sumMean': 'Σ sel 1 sampai {n} dari {total} = ',
    'sumMeanDone': '{s}; GAP{c} = {s} ÷ {n} = ',
    'where': 'sel (x = {x}, y = {y}) · {n} dari {total}',
}
S7_CONV_PICK = 'Conv yang dianimasikan'
S7_CONV_A = 'conv a (pertama)'
S7_CONV_B = 'conv b (kedua)'
S7_AFTER_A = 'setelah BatchNorm + ReLU'
S7_AFTER_B = 'block output'
S7_SRC_INNER = 'output ReLU pertama di block ini'
S3_FORMULA = 'Rumus lengkap: piksel (x = {x}, y = {y})'
LG3_X = 'nilai tensor input di posisi (x, y)'
LG3_I = 'nilai piksel gambar hasil resize (Langkah 2), 0–255: {v}'
LG3_255 = 'nilai piksel terbesar; hasil bagi selalu antara 0 dan 1'
S3_RESULT = 'Hasilnya **{x}**, disimpan sebagai float32.'

# step 5
S5_TITLE = 'Langkah 5 · BatchNorm dan ReLU'
S5_BEFORE = 'Sebelum: output conv1, channel {c} ({s}×{s})'
S5_AFTER = 'Sesudah: output BatchNorm + ReLU, channel {c} ({s}×{s})'
S5_T_BEFORE = 'Sebelum (output conv1)'
S5_T_AFTER = 'Sesudah (output BatchNorm + ReLU)'
S5_BEFORE_SHORT = 'sebelum'
S5_AFTER_SHORT = 'sesudah'
S5_FORMULA = 'Rumus lengkap: posisi (x = {x}, y = {y}), channel {c}'
S5_RESULT = 'Hasilnya **{a}**.'
S5_NEG = 'Nilai negatif dijadikan 0 oleh ReLU.'
LG5_Z = 'output conv1 di posisi ini (Langkah 4): {z}'
LG5_STATS = (
    'mean ({mu}) dan variance ({var}) output conv1 channel c. **Bukan hasil belajar**, tetapi statistik: selama '
    'training, mean dan variance setiap batch dirata-ratakan secara bergerak (running = {keep} × running + {m} × '
    'nilai batch), sehingga mendekati mean dan variance di seluruh data training. Tersimpan di checkpoint '
    '(bn1.running_mean, bn1.running_var) dan dibekukan saat inference, jadi hasilnya tidak bergantung pada gambar lain'
)
LG5_AFFINE = (
    'scale ({g}) dan shift ({b}) channel c. **Dipelajari** dengan gradient descent seperti weight conv, {init}. '
    'Gunanya: setelah dinormalisasi, setiap channel boleh diskalakan dan digeser lagi sesuai kebutuhan model. '
    'Tersimpan di checkpoint (bn1.weight, bn1.bias)'
)
LG5_INIT_IMAGENET = 'dimulai dari nilai ResNet-34 pretrained ImageNet (termasuk μ dan σ² awal)'
LG5_INIT_NONE = 'dimulai dari γ = 1 dan β = 0 (training dari awal, tanpa pretrained)'
LG5_EPS = (
    'konstanta tetap {e} (default PyTorch). Bagian dari definisi lapisan BatchNorm: tidak dipelajari dan tidak '
    'tersimpan di checkpoint. Mencegah pembagian dengan 0 jika variance sebuah channel ≈ 0'
)
LG5_T = 'output BatchNorm'
LG5_A = 'output ReLU, yaitu hasil langkah ini'

# step 6
S6_TITLE = 'Langkah 6 · Max Pooling'
S6_FORMULA = 'Rumus lengkap: posisi (x = {x}, y = {y}), channel {c}'
S6_RESULT = 'Nilai max dari {n} nilai: **{p}**.'
S6_EDGE = 'Sebagian window berada di luar feature map; bagian itu tidak ikut dihitung.'
LG6_OUT = 'nilai output max pooling di posisi (x, y)'
LG6_IN = 'output BatchNorm + ReLU channel {c} (Langkah 5), tabel Input'
LG6_P = 'padding: {p} (posisi di luar feature map tidak ikut dihitung, bukan bernilai 0)'

# step 7
S7_TITLE = 'Langkah 7 · Residual Stage (layer1–layer4)'
S7_BLOCK = 'Block'
S7_BLOCK_FMT = 'layer{s} · block {b} · {c} channel · {h}×{w}'
S7_TABLE = 'Perhitungan di posisi (x = {x}, y = {y}), channel {c}'
S7_COL_STEP = 'Operasi'
S7_COL_VALUE = 'Nilai'
S7_CONV = 'conv 3×3{st} ({n} perkalian)'
S7_STRIDE = ', stride 2'
S7_BN = 'BatchNorm'
S7_RELU = 'ReLU'
S7_FX = 'BatchNorm → **F(x)**'
S7_ID = 'Shortcut: **x** (block input, tidak diubah)'
S7_DOWN = 'Shortcut: conv 1×1, stride 2 + BatchNorm ({n} perkalian)'
S7_SUM = 'F(x) + shortcut'
S7_OUT_ROW = 'ReLU → **block output**'
LG7_CIN = 'jumlah channel input conv: {n} untuk conv pertama (block input); conv kedua memakai channel block ini'
LG7_CPRIME = 'channel input, dari 0 sampai {last}'
LG7_W = 'filter weight 3×3 hasil training, untuk channel output c dan channel input c′'
LG7_IN = (
    'untuk conv pertama: block input, yaitu {src}; untuk conv kedua: output ReLU di baris atasnya. Di luar feature map '
    'bernilai 0 (padding 1)'
)
LG7_SRC_POOL = 'output max pooling (Langkah 6)'
LG7_SRC_PREV = 'output block sebelumnya ({lbl})'
LG7_S = 'stride: {s} untuk conv pertama, 1 untuk conv kedua'
LG7_F = (
    'output residual branch: conv → BatchNorm → ReLU → conv → BatchNorm (baris "BatchNorm → F(x)"); x di sini adalah '
    'seluruh block input, bukan koordinat'
)
LG7_SHORT_ID = 'block input apa adanya, di posisi dan channel yang sama'
LG7_SHORT_DOWN = (
    'conv 1×1 dengan stride 2 + BatchNorm terhadap block input, karena ukuran dan jumlah channel berubah di block ini'
)
LG7_BN = 'rumus sama dengan Langkah 5, dengan γ, β, μ, σ² milik layer ini'

# step 8
S8_TITLE = 'Langkah 8 · Global Average Pooling'
S8_BARS = 'Hasil: {n} nilai GAP, satu per channel'
S8_AX_CH = 'Channel'
S8_AX_VAL = 'GAP'
S8_FORMULA = 'Rumus lengkap: GAP channel {c}'
LG8_GAP = 'Global Average Pooling channel c, yaitu mean semua nilai feature map channel c'
LG8_FMAP = 'output layer4 (block terakhir Langkah 7), channel {c} (tabel di atas)'
LG8_HW = 'tinggi dan lebar feature map: {h} × {w} = {n} posisi'
LG8_SUM = 'jumlah semua {n} nilai di tabel: {t}'
S8_RESULT = 'GAP channel {c} = **{g}**. Ke-{n} nilai GAP ini menjadi input Linear Layer (Langkah 9).'

# steps 9-12 (output)
OUT_NO_LOGITS = 'Logit tersimpan untuk run, seed dan split ini tidak ditemukan.'
OUT_NOT_FOUND = 'Sendi ini tidak ada di logit tersimpan run ini.'
GRADE = 'Grade {g}'

# step 9
S9_TITLE = 'Langkah 9 · Linear Layer'
S9_GRADE = 'Grade'
S9_CAM = 'Class activation map per grade (arahkan kursor ke gambar)'
S9_CAM_NOTE = 'Σ weight × feature map layer4 + bias. Mean tiap map = logit grade itu.'
S9_CAM_TIP = ['Grade {g}', 'Logit {z}']
S9_FORMULA = 'Rumus lengkap: logit grade {g}'
S9_CONTRIB = (
    'Kontribusi tiap channel = GAP × weight. Ditampilkan {n} channel dengan kontribusi terbesar (nilai mutlak); '
    'sisanya dijumlahkan dalam satu baris:'
)
S9_COL_CH = 'Channel'
S9_COL_GAP = 'GAP'
S9_COL_W = 'Weight'
S9_COL_PROD = 'GAP × weight'
LG9_Z = 'logit grade k, yaitu skor mentah grade itu sebelum diubah menjadi probability'
LG9_K = 'grade yang dipilih: {g} (grade yang ada: {gs}; tidak ada grade 4 di dataset)'
LG9_GAP = 'output Langkah 8 untuk channel c ({n} nilai)'
LG9_W = 'weight Linear Layer hasil training ({k} × {n} angka: satu baris per grade, satu kolom per channel)'
LG9_B = 'bias Linear Layer untuk grade k, hasil training: {b}'
S9_REST = '{n} channel lainnya'
S9_BIAS = 'Bias'
S9_TOTAL = '**Logit**'
S9_ALL = 'Logit semua grade'
S9_COL_CPU = 'Logit (perhitungan ini, CPU)'
S9_COL_OFF = 'Logit official'
S9_LA_TITLE = 'Catatan: logit adjustment (hanya saat training)'
S9_LA_OFF = 'Run ini tidak memakai logit adjustment (τ = 0): loss training dihitung langsung dari logit z.'
S9_LA_TEXT = (
    'Data training sangat tidak seimbang: grade 0 jauh lebih banyak daripada grade lain. Saat training, loss '
    'dihitung dari **z + τ · ln π**, bukan dari z, dengan τ = {t}. Offset ini paling negatif untuk grade yang '
    'paling jarang. Saat inference, termasuk di langkah ini, offset **tidak** ditambahkan: logit di atas adalah '
    'output model apa adanya.'
)
S9_LA_N = 'Jumlah sendi training'
S9_LA_TOTAL = 'Jumlah'
S9_LA_EFFECT = (
    'Akibatnya: supaya tetap bisa menebak grade langka dengan benar saat training, model terpaksa belajar memberi '
    'logit yang lebih tinggi untuk grade itu. Saat inference offset-nya hilang, sehingga logit grade langka tidak '
    'tenggelam oleh grade 0. Pengaruhnya sudah tertanam di weight, jadi tidak ada langkah tambahan di sini.'
)
LG9_LA_L = 'loss yang diminimalkan saat training'
LG9_LA_CE = 'cross-entropy: −ln(probability grade yang benar), dari softmax'
LG9_LA_Z = 'logit dari lapisan ini (5 nilai, satu per grade)'
LG9_LA_TAU = 'kekuatan logit adjustment, {t} untuk run ini (train.logit_adjust_tau)'
LG9_LA_PI = 'prior: proporsi setiap grade di data training ({n} sendi, train.json seed {s}), dibatasi minimal 1e-8'
LG9_LA_Y = 'grade yang benar (label)'
S9_OFFICIAL = (
    'Logit official dihitung saat inference di GPU dan dipakai di Langkah 10–12. Selisih kecil dengan perhitungan CPU '
    'ini berasal dari perbedaan hardware.'
)

# step 10
S10_TITLE = 'Langkah 10 · Temperature Scaling'
S10_CHART = 'Probability per grade'
S10_SERIES_1 = 'Tanpa temperature (T = 1)'
S10_SERIES_T = 'Dengan T = {t}'
S10_AX_P = 'Probability'
S10_FORMULA = 'Rumus lengkap: probability per grade'
LG10_P = 'probability grade k setelah temperature scaling'
LG10_Z = 'logit official grade k (Langkah 9, kolom Logit official)'
LG10_T = 'temperature {t} untuk seed {seed}, {why}'
LG10_T_GRID = (
    'dipilih saat calibration dari {n} kandidat T ({lo}–{hi}): nilai dengan NLL terkecil pada {m} sendi '
    'validation split (bagian tune)'
)
LG10_T_PLAIN = 'dipilih saat calibration'
LG10_J = 'semua {n} grade (penjumlahan di penyebut, baris Jumlah)'
LG10_EXP = 'fungsi eksponensial, e pangkat nilai di dalam kurung'
S10_COL_Z = 'Logit z'
S10_COL_ZT = 'z / T'
S10_COL_EXP = 'exp(z / T)'
S10_COL_P = 'Probability'
S10_COL_P1 = 'Probability (T = 1)'
S10_SUM = 'Jumlah'
S10_RESULT = 'Probability tertinggi: **Grade {g}** ({p}). Temperature tidak mengubah urutan grade.'
S10_INTRO = (
    'Langkah ini adalah **calibration**: probability yang dikeluarkan model dibuat sesuai dengan seberapa sering '
    'model benar. Logit dibagi T sebelum softmax. T > 1 membuat probability lebih landai (model kurang yakin), '
    'T < 1 membuatnya lebih tajam. Urutan grade, dan karena itu grade yang dipilih, tidak berubah.'
)
S10_WHY_TITLE = 'Mengapa T = {t}?'
S10_WHY = (
    'Pada validation split (bagian tune), tanpa temperature (T = 1) rata-rata probability tertinggi adalah '
    '**{c1} %**, padahal grade itu hanya benar **{a} %** kali: model {mood}. Dengan T = {t}, rata-rata probability '
    'tertinggi menjadi **{ct} %**, hampir sama dengan akurasinya.'
)
S10_OVER = '**terlalu yakin**'
S10_UNDER = '**kurang yakin**'
S10_SEARCH = 'Cara memilih T: NLL untuk {n} kandidat'
S10_HOW = (
    '1. Pasien validation split diurutkan, lalu dibagi selang-seling: **{pt} pasien ({nt} sendi)** untuk memilih T '
    '(bagian tune), **{pc} pasien ({nc} sendi)** lainnya untuk conformal prediction di Langkah 11. Data test tidak '
    'dipakai.\n'
    '2. Untuk setiap kandidat T ({n} nilai, {lo}–{hi}), setiap sendi bagian tune dihitung probability-nya dengan '
    'rumus Langkah 10, lalu diambil probability **grade yang benar** p.\n'
    '3. Loss satu sendi = −ln p. Probability tinggi untuk grade yang benar memberi loss kecil; yakin tapi salah '
    'memberi loss besar.\n'
    '4. NLL(T) = rata-rata loss semua sendi bagian tune.\n'
    '5. T dengan NLL terkecil dipakai: **T = {t}**.'
)
S10_CAND = 'NLL setiap kandidat T'
S10_EX = 'Loss sendi bagian tune, dikelompokkan menurut tebakannya'
S10_EX_N = 'Jumlah sendi'
S10_EX_LOSS = 'Rata-rata −ln p (T = {t})'
S10_EX_RIGHT = 'Tebakan benar'
S10_EX_WRONG = 'Tebakan salah'
S10_EX_ALL = 'Semua (= NLL)'
S10_EX_NOTE = (
    'p = probability grade yang benar. T = {t} sedikit merugikan sendi yang ditebak benar (keyakinannya turun), '
    'tetapi jauh menolong sendi yang ditebak salah (tidak lagi yakin tapi salah). Secara total NLL turun, karena '
    'itu T = {t} yang dipilih. Kelompoknya sama untuk semua T karena urutan grade tidak berubah.'
)
LG10S_NLL = 'negative log-likelihood untuk kandidat T'
LG10S_N = 'jumlah sendi bagian tune: {n} sendi dari {p} pasien'
LG10S_I = 'nomor sendi, dari 1 sampai N'
LG10S_Y = 'grade yang benar (label) sendi i'
LG10S_P = 'probability yang diberikan pada grade yang benar sendi i, dengan temperature T'
LG10S_Z = 'logit grade k sendi i, tersimpan dari inference validation split (val_logits.npz)'
LG10S_T = 'kandidat temperature: {n} nilai dari {lo} sampai {hi}'
LG10S_LN = 'logaritma natural'
S10_COL_CONF = 'Rata-rata probability tertinggi'
S10_COL_ACC = 'Akurasi'
S10_NLL = (
    'NLL (negative log-likelihood) = rata-rata −ln(probability yang diberikan pada grade yang benar). Makin kecil, '
    'makin baik probability-nya. T dengan NLL terkecil yang dipakai. Akurasi sama untuk semua T karena urutan grade '
    'tidak berubah.'
)

# step 11
S11_TITLE = 'Langkah 11 · Conformal Range'
S11_FORMULA = 'Rumus lengkap: APS score dan set'
LG11_S = (
    'APS score grade k: jumlah probability semua grade yang probability-nya lebih besar dari $p_k$, '
    'ditambah $p_k$ sendiri'
)
LG11_P = 'probability dari Langkah 10 (dengan temperature)'
LG11_Q = (
    'threshold grade k dari calibration: APS score grade sebenarnya pada {n} sendi calibration (bagian lain '
    'validation split), lalu diambil nilai ke-⌈(n + 1)(1 − α)⌉ terkecil, dengan n = jumlah sendi calibration grade itu '
    '(atau group-nya)'
)
LG11_A = 'tingkat error yang diizinkan: {a}, jadi target coverage {c}%'
LG11_SET = 'grade dengan $s_k \\le q_k$; grade dengan probability tertinggi (top-1) selalu masuk'
LG11_RANGE = 'dari grade terkecil sampai grade terbesar di set'
LG11_DGCP = (
    'Grade dengan sedikitnya {m} sendi calibration memakai threshold sendiri; grade yang lebih jarang memakai '
    'threshold group-nya.'
)
S11_AX_S = 'APS score'
S11_LEG_IN = 'Masuk set'
S11_LEG_OUT = 'Tidak masuk set'
S11_COL_P = 'Probability'
S11_COL_S = 'APS score'
S11_COL_Q = 'Threshold q'
S11_SRC = 'Threshold dari calibration: {s}.'
S11_COL_IN = 'Masuk set?'
S11_SRC_CLASS = 'grade {g} (n = {n})'
S11_SRC_GROUP = 'group {gs} (n = {n})'
S11_SRC_ALL = 'semua grade (n = {n})'
S11_YES = 'ya'
S11_NO = 'tidak'
S11_TOP1 = 'ya (top-1, meskipun s > q)'
S11_SET = 'Set = {{{s}}}, jadi conformal range = **[{lo}, {hi}]**.'
S11_FILLED = 'Grade {gs} tidak masuk set, tapi berada di antara batas range sehingga ikut di dalam range.'
S11_COVERAGE = 'α = {a}: range ini memuat grade sebenarnya pada sedikitnya {c}% sendi (coverage).'
S11_INTRO = (
    'Langkah 10 memberi satu tebakan, tetapi probability-nya tidak menjamin apa-apa. Langkah ini mengubahnya '
    'menjadi **range grade** yang memuat grade sebenarnya pada sedikitnya **{c} %** sendi (α = {a}), dalam tiga '
    'tahap: A. APS score setiap grade, B. threshold q dari data calibration, C. grade dengan APS score ≤ q masuk set.'
)
S11_A = 'A · APS score: probability yang dikumpulkan sampai grade itu terambil'
S11_A_HOW = (
    'Grade diambil satu per satu mulai dari probability terbesar, sambil menjumlahkan probability-nya. '
    'APS score grade k = jumlah yang sudah terkumpul saat grade k terambil, termasuk $p_k$ sendiri.'
)
S11_A_RANK = 'Urutan'
S11_A_SUM = 'APS score s = probability yang terkumpul'
S11_A_NOTE = (
    'Score kecil: grade itu cepat terambil (model menganggapnya mungkin). Score mendekati 1: grade itu baru '
    'terambil di akhir.'
)
S11_B = 'B · Threshold q: biasanya perlu mengumpulkan berapa sampai grade yang benar terambil'
S11_B_HOW = (
    '1. Ambil {n} sendi calibration (bagian validation split yang tidak dipakai memilih T); grade benarnya '
    'diketahui.\n'
    '2. Hitung APS score **grade yang benar** setiap sendi, seperti tabel A.\n'
    '3. Kelompokkan menurut grade benarnya, lalu urutkan dari kecil ke besar.\n'
    '4. q = nilai yang memiliki sedikitnya {c} % score di bawahnya: nilai ke-⌈(n + 1) × {a}⌉ terkecil. '
    '"+ 1" adalah koreksi kecil agar jaminannya berlaku untuk sendi baru.'
)
S11_B_AX_S = 'APS score grade benar'
S11_B_AX_N = 'Jumlah sendi'
S11_B_UNDER = '≤ q'
S11_B_OVER = '> q'
S11_B_CAP = 'n = {n} · nilai ke-{r} terkecil = q = {q} (garis kuning) · {k} sendi ({pc} %) ≤ q'
S11_B_INF = (
    'n = {n}: nilai ke-{r} tidak ada, jadi q = ∞ dan grade ini selalu masuk set (terlalu sedikit sendi untuk '
    'threshold yang terjamin)'
)
S11_B_SRC = 'Sumber score'
S11_B_RANK = 'Nilai ke-'
S11_C = 'C · Masuk set jika APS score ≤ threshold'
S11_C_CHART = 'Batang: APS score grade itu pada sendi ini (tabel A). Garis kuning: threshold q grade itu (tabel B).'
S11_C_CMP = 's dibanding q'
S11_C_NOTE = (
    'Artinya: grade k masuk jika ia sudah terambil dengan pengumpulan yang biasanya cukup untuk sendi bergrade k. '
    'Mengapa terjamin {c} %: jika grade sebenarnya g, APS score-nya berperilaku seperti score sendi calibration '
    'bergrade g, dan {c} % score itu ≤ q. Grade dengan probability tertinggi (top-1) selalu masuk, juga ketika '
    'model sangat yakin sehingga s-nya melewati q, supaya set tidak pernah kosong.'
)
LG11_N = 'jumlah sendi calibration grade itu, atau group-nya (tabel B)'

# step 12
S12_TITLE = 'Langkah 12 · Hasil Akhir'
S12_LEGEND = (
    'Biru: range satu grade. Kuning: range lebih dari satu grade (perlu review). Klik kotak untuk memilih sendi.'
)
S12_PRED = 'Predicted grade'
S12_RANGE = 'Conformal range'
S12_LABEL = 'Label dataset'
S12_SAME = 'Predicted grade sama dengan label dataset.'
S12_INSIDE = 'Predicted grade berbeda dengan label dataset, tapi label ada di dalam conformal range.'
S12_OUTSIDE = 'Label dataset berada di luar conformal range.'
S12_SEEDS = 'Sendi ini di setiap seed'
S12_PROB = 'Probability'
S12_SEEDS_NOTE = (
    'Setiap seed adalah model terpisah: resep sama, dilatih dengan seed acak berbeda, dengan T dan threshold '
    'sendiri. Angka di tesis adalah rata-rata {n} seed. Halaman ini memakai seed {s} (sidebar, ditebalkan).'
)
S12_HAND = 'Semua sendi tangan ini'
S12_COL_JOINT = 'Sendi'
S12_TOTAL = 'Total'
S7_CHAIN = {  # rows of the "after the conv" table, per animated conv
    'a': ['conv a', 'BatchNorm', 'ReLU'],
    'b': ['conv b', 'BatchNorm = F(x)', 'shortcut', 'F(x) + shortcut', 'ReLU = output'],
}
