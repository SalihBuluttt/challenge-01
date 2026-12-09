# Gerçek Zamanlı Karanlıkta Görüntü İyileştirme (Zero-DCE++)

T3-GEM-01 kartı üzerinde düşük ışıklı kamera görüntülerini gerçek zamanlı olarak aydınlatan, 51.9 KB boyutunda ultra hafif derin öğrenme uygulaması.

## Problem ve kullanım senaryosu

Düşük ışıklı iç ve dış mekânlarda (gece izleme, otonom araç/İHA görüş sistemleri ve güvenlik kameraları) standart kameralar detay kaybı ve yüksek karanlık nedeniyle kullanılamaz görüntüler üretir. Görüntünün buluta gönderilip işlenmesi yüksek gecikme, bant genişliği maliyeti ve veri gizliliği sorunlarına yol açar. İyileştirme işleminin doğrudan T3-GEM-01 kartı üzerinde uçta (edge) yapılması; internet bağlantısı olmadan, düşük gecikmeyle ve gerçek zamanlı olarak temiz görüntü elde edilmesini sağlar.

## Donanım düzeneği

- **Kart:** T3-GEM-01 (Texas Instruments AM67A, TIDL hızlandırıcı)
- **Sensör:** Standart USB webcam (canlı demo aşamasında kullanılan kesin model adı ve düzenek fotoğrafı `docs/` klasörüne eklenecektir)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# Kurulum (referans ortamda hazır gelen numpy, onnxruntime ve görüntü işleme paketleri kullanılır)
pip install -r takimlar/sigma-aero-salih/requirements.txt

# Test seti üzerinde doğrudan çalıştırma
./takimlar/sigma-aero-salih/degerlendir.sh

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim sigma-aero-salih
```

## Model

- **Mimari:** TIDL uyumlu Zero-DCE++ (derinlik-ayrılabilir konvolüsyonlu 7 katmanlı eğri tahmin ağı, 11.299 parametre, giriş boyutu `1×3×240×320`). Geliştirme sürecinde ayrıca 103.830 parametreli (412.6 KB) U-Net destekli v2 mimarisi de eğitilip kıyaslanmış; v1 mimarisi detay keskinliği, daha yüksek PSNR (19.83 dB vs. 19.50 dB) ve 8 kat küçük boyutu nedeniyle seçilmiştir.
- **Model biçimi:** ONNX (Opset 13)
- **Model dosyaları:** `model/zero_dce_pp_240x320.onnx` (51.9 KB, doğrudan repoda yer almaktadır)
- **Görev türü:** Düşük ışıkta görüntü iyileştirme (Low-Light Image Enhancement)
- **Başarım metriği ve gerekçesi:** Ana metrik olarak **PSNR (dB)** ve ek metrik olarak **SSIM** kullanılmıştır. Görüntü iyileştirme görevinde PSNR piksel düzeyindeki aydınlatma doğruluğunu, SSIM ise yapısal netlik ve doku korunumunu nesnel biçimde ölçer.
- **Eğitim verisi:** LOL (Low-Light) Dataset `our485` bölümü (485 adet eşleşmiş karanlık/normal ışık görüntüsü, 400×600, çoğunlukla iç mekân doğal düşük ışık çekimleri). Kaynak: [Kaggle - soumikrakshit/lol-dataset](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset) (Orijinal çalışma: Wei et al., BMVC 2018).
- **Test verisi:** `test-seti/` klasöründe LOL Dataset'in resmi `eval15` bölümü (`low/` ve `high/` alt klasörlerinde 15 adet eşleşmiş görüntü çifti) yer almaktadır. Eğitimde kullanılan 485 görüntüden tamamen ayrıktır.
- **Eğitim süreci:** Google Colab T4 GPU üzerinde PyTorch ile 80 epoch, batch boyutu 8, Adam optimizer (lr=1e-3, CosineAnnealingLR), L1 + Total Variation (TV) hibrit kayıp fonksiyonu ile sıfırdan eğitilmiştir. Eğitim betiği `training/egit_v1.py` dosyasında yer almaktadır.
- **Hızlandırıcıya derleme:** Model yalnızca TIDL dostu standart operatörlerden (`Conv`, `ReLU`, `Concat`, `Tanh`, temel aritmetik ve `Clip`) oluşacak şekilde tasarlanmıştır. T3-GEM-01 üzerinde `TIDLExecutionProvider` derleme adımları kart testi tamamlandığında bu bölüme işlenecektir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** T3-GEM-01 kartı üzerinde TIDL derlemesi ve katman profili çıkarıldıktan sonra kesin dağılım eklenecektir.
- **Hazır model kullanıldıysa:** Hazır ağırlık kullanılmamıştır; model sıfırdan eğitilmiştir.

## Sonuçlar

![Örnek Çıktılar](docs/ornek_sonuc.png)

Yerel x86 CPU ortamında (`CPUExecutionProvider`) `test-seti/` (15 görüntü) üzerinde `degerlendir.sh` ile elde edilen ilk doğrulama sonuçları (T3-GEM-01 üzerinde `olcum/calistir.py` ile alınan TIDL ve ARM CPU sonuçları kart erişimi sonrası güncellenecektir):

| Metrik | Değer |
|---|---|
| PSNR (dB) | 19.8345 (Başlangıç: 7.8125 dB, Kazanç: +12.0219 dB) |
| SSIM | 0.7662 |
| FPS (Yerel x86 CPU referansı) | 98.96 |
| Gecikme ortalama / p95 (ms) | 10.11 / 10.51 |

T3-GEM-01 üzerindeki TIDL hızlandırıcılı ve yalnız CPU karşılaştırması kart ölçümleri tamamlandığında tabloya eklenecektir.

## Demo videosu

30–90 saniyelik kesintisiz canlı çalışma videosu, fiziksel T3-GEM-01 kartı ve USB kamera düzeneği ile çekildikten sonra YouTube bağlantısı buraya eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Proje mimarisinin TIDL uyumluluğu açısından değerlendirilmesi, eğitim/çıkarım betiklerinin hazırlanması ve dokümantasyonun düzenlenmesinde Google Gemini asistanından yararlanılmıştır.

## Takım ve lisans

- **Takım:** sigma-aero-salih
- **Takım Kaptanı:** @SalihBuluttt
- **Üyeler:** @SalihBuluttt
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** LOL Dataset (Wei et al., BMVC 2018 / Kaggle), PyTorch (BSD-3-Clause), ONNX Runtime (MIT), NumPy (BSD-3-Clause), Pillow (MIT-CMU).