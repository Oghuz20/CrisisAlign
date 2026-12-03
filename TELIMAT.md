# GPU-da tam öyrətmə üçün təlimat

Bu təlimat layihənin bütün eksperimentlərini GPU olan kompüterdə işlətmək üçündür:
5 model (text, image, multimodal, multimodal + modality dropout, multimodal + swap augmentation) × 3 seed = 15 öyrətmə.
Bu, **versiya 5**-dir: nəticələr `runs/v5/` və `report/figures/v5/` qovluqlarına yazılır,
versiya 1–4-ün nəticələri toxunulmaz qalır.
**Versiya 5 = versiya 4 + daha güclü modellər:** mətn üçün DistilBERT əvəzinə **BERTweet**
(tvitlər üzərində öyrədilmiş model), şəkil üçün MobileNetV3 əvəzinə **CLIP ViT-B/16**.
İlk işlədəndə bu iki model internetdən yüklənir (~1 GB, bir dəfə).
Versiya 4 = versiya 3 (şəbəkələrin daxilində güclü regularizasiya) + aşağıdakılar: şəkil etiketində nadir siniflərə çəki ("zərər görmüş şəxslər" ×1.5) və
xəbərdarlığın iki yeni hesablanma üsulu (cədvəllərdə `[labels]` və `[hybrid]` sətirləri).
Data hazırlığı da yeniləndi: test/validation şəkillərinin train-dəki nüsxələri silinir və hər
post üçün yekun qərar (sinif və ya "insandan soruş") hesablanır. Köhnə `data/processed`
qovluğu varsa, `reproduce` onu avtomatik yenidən qurur (şəkillərin yoxlanışı ilə ~5–15 dəqiqə).
**Vacib:** tam öyrətmə GPU tapmasa, artıq CPU-da gizlicə davam etmir, xəta verib dayanır.
Bu xətanı görsəniz, 3-cü addımı (PyTorch-un CUDA versiyası) yenidən edin.
Modellər böyük olduğu üçün v5 RTX 5070 Ti (16 GB) kimi kartda təxminən **3–5 saat** çəkir
(v4: 1.5–2.5 saat). GPU yaddaşı çatmasa (out of memory): `--extra --workers 6 --batch-size 16`.

## 1. Kodu götür
GitHub-dan:
```
git clone https://github.com/Oghuz20/CrisisAlign.git
cd CrisisAlign
```
və ya göndərilən `DL_final_project_3_code.zip` faylını aç.

## 2. Virtual mühit
```
python -m venv .venv
.venv\Scripts\activate
```

## 3. ƏVVƏLCƏ PyTorch-un GPU versiyası
pytorch.org → "Get Started" səhifəsində öz CUDA versiyanı seç və verilən `pip install torch torchvision ...` əmrini işlət.
Adi `pip install torch` CPU versiyasını qurur, GPU işləməz.

**RTX 50 seriyası (məsələn, 5070 Ti) üçün vacib:** bu kartlar (Blackwell) **CUDA 12.8 və ya daha yeni**
PyTorch versiyası tələb edir. pytorch.org-da CUDA 12.8+ variantını seçin. Köhnə CUDA versiyası ilə
"no kernel image is available" xətası çıxa bilər.

## 4. Qalan paketlər
`requirements.txt`-i BU MƏRHƏLƏDƏ işlətmə (GPU torch-u CPU versiyası ilə əvəz edə bilər). Bunu işlət:
```
pip install transformers pandas numpy scikit-learn pillow ftfy matplotlib huggingface_hub
```

## 5. GPU-nu yoxla (True çıxmalıdır)
```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Versiyanın sonunda `+cpu` yazılırsa və ya `False` çıxırsa, PyTorch CPU versiyasıdır:
`pip uninstall -y torch torchvision` edib 3-cü addımı təkrarlayın.

## 6. Datanı yüklə (~1.9 GB)
```
hf download QCRI/CrisisMMD --repo-type dataset --local-dir CrisisMMD
```

## 7. Əvvəl qısa yoxlama (~10 dəqiqə)
```
python -m src.reproduce --quick --extra --workers 6
```

## 8. Tam iş (v5: ~3–5 saat)
Kod artıq klonlanıbsa, əvvəlcə **main** branch-a keç və yeniləmələri gətir
(başqa branch-dasansa, məsələn `fix/overfitting-analysis`, `git pull` yeni kodu gətirməz):
```
git checkout main
git pull
git log --oneline -1
```
Son əmr `v5: ...` ilə başlayan commit (və ya daha yeni) göstərməlidir. Əks halda kod köhnədir:
`git pull`-u təkrarla. Öyrətmə başlayanda `Image-label class weights: affected_individuals 1.5 ...`
sətri çıxmalıdır, multimodal öyrətmənin sətrində isə təxminən `220 M params` yazılmalıdır
(v4-də 71 M idi). Belə deyilsə, köhnə kod işləyir — dayandır və yaz.
`git checkout main` "local changes would be overwritten" xətası versə, əvvəlcə `git stash` işlət.
Sonra iki əmr, ARDICIL (birincisi öyrədir və validation-da yoxlayır, ikincisi eyni modelləri test-də yoxlayır):
```
python -m src.reproduce --extra --workers 6
python -m src.reproduce --split test --extra --workers 6
```
İkinci əmr modelləri yenidən öyrətmir, yalnız test qiymətləndirməsi edir (~10 dəqiqə).
Sonda 3 seed-in ansamblını və "kritik həyəcan" cədvəlini də hesablayır (`runs/v5/ensemble/`).
Hazır nəticələr üzərində bunu ayrıca da işlətmək olar (GPU lazım deyil): `python -m src.ensemble` (v4 nəticələri üçün: `python -m src.ensemble --experiment v4`)
Yarımçıq kəsilsə, eyni əmri təkrar işlət: bitmiş öyrətmələri atlayır.
GPU yaddaşı çatmasa (out of memory): `--extra --workers 6 --batch-size 16`.
Prosessor zəifdirsə və ya kompüter donursa, `--workers 6` əvəzinə `--workers 2` yazın.

## 9. Nəticələri geri göndər
GitHub ilə: `runs/v5/` və `report/figures/v5/` qovluqlarını commit edib push et:
```
git add runs/v5 report/figures/v5   # runs/v5/ensemble daxil
git commit -m "Version 5 runs: validation and test results"
git push
```
(`.pt` faylları `.gitignore`-a görə avtomatik çıxarılır).
Və ya bu iki qovluğu zip edib göndər (`.pt` faylları lazım deyil).
Xəta çıxsa, xəta mətnini olduğu kimi göndər.
