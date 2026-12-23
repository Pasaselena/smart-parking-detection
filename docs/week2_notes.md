# 2. Hafta Notları: Ön İşleme (Gri → Bulanık → Siyah-Beyaz)

## Bu hafta ne yaptık?

1. Renkli kareyi gri tonlamaya çevirdik.
2. Gaussian blur ile küçük gürültüleri yumuşattık.
3. Adaptive threshold ile arabaların detaylarını beyaz, düz asfaltı siyah yaptık.
4. Bu üç adımı `process_frame()` adında tek bir fonksiyonda birleştirdik ve sonucu ikinci bir pencerede ("Processed") gösterdik.

Bu haftanın amacı şuydu: 3. haftada "beyaz piksel say" diyebilmek için önce görüntüyü beyaz pikselleri anlamlı olacak hale getirmemiz gerekiyordu.

---

## Temel kavramlar

### 1. Neden gri tonlama?
Renkli bir pikselde 3 değer vardır (B, G, R). Gri bir pikselde sadece 1 değer vardır (0 = siyah, 255 = beyaz). Bizim için arabanın rengi önemli değil, sadece **orada bir şey olup olmadığı** önemli. Gri tonlama işi 3 kat azaltır, bu da Raspberry Pi gibi yavaş cihazlarda fark yaratır.

```python
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
```

### 2. Gaussian blur: gürültüyü yumuşatmak
Kamera görüntüsünde rastgele küçük noktalar (gürültü) olur. Bunlar bırakılırsa threshold sonrası boş asfaltta bile beyaz noktalar çıkar. Blur her pikseli komşularının ortalamasına yaklaştırır. Gözlüğü biraz buğulamak gibi düşünebilirsin: ince detaylar kaybolur, büyük şekiller kalır.

```python
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
```
- `(5, 5)`: her pikselin etrafındaki 5x5'lik alana bakılır. Sayı büyüdükçe görüntü daha çok bulanıklaşır. Tek sayı olmak zorundadır, çünkü ortada bir merkez piksel olmalı.
- `0`: bulanıklık miktarını OpenCV pencere boyutuna göre kendisi hesaplar.

### 3. Adaptive threshold: siyah-beyaza çevirmek
Normal threshold tüm resim için tek bir sınır kullanır ("130'dan açıksa beyaz"). Ama otoparkın bir köşesi gölgede, diğeri güneşte olabilir. Tek sınır bir tarafta işe yarar, diğer tarafta bozulur.

Adaptive threshold her pikseli **kendi mahallesiyle** karşılaştırır: "Bu piksel etrafındakilerden belirgin şekilde farklı mı?" Böylece ışık değişse bile kenarlar ve detaylar yakalanır.

```python
binary = cv2.adaptiveThreshold(blurred, 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 25, 16)
```
| Parametre | Anlamı |
|---|---|
| `255` | Şartı sağlayan piksel bu değeri alır (beyaz) |
| `ADAPTIVE_THRESH_GAUSSIAN_C` | Mahalle ortalaması alınırken yakın komşulara daha çok ağırlık verilir |
| `THRESH_BINARY_INV` | **INV = ters.** Detaylar beyaz, düz alanlar siyah olur. Biz beyazları sayacağımız için bu yönü istiyoruz |
| `25` | Mahallenin boyutu (25x25 piksel). Tek sayı olmalı |
| `16` | Ne kadar farklı olunca "detay" sayılacağı. Büyütürsen daha az beyaz çıkar (gürültü azalır ama ince detaylar da kaybolabilir) |

### 4. `process_frame`: üç istasyonlu bant
```python
def process_frame(frame):
    gray = to_gray(frame)
    blurred = blur(gray)
    binary = threshold(blurred)
    return binary
```
Bir fabrika bandı gibi: her istasyon bir öncekinin çıktısını alır. Her adımı ayrı fonksiyonda tutmak test etmeyi kolaylaştırır. Örneğin sadece blur'u değiştirmek istersem tek bir fonksiyona dokunurum.

---

## Değişen dosyalar

| Dosya | Ne değişti? |
|---|---|
| `src/preprocess.py` | Yeni dosya: `to_gray`, `blur`, `threshold`, `process_frame` |
| `main.py` | Her karede `process_frame()` çağrılıyor ve sonuç "Processed" penceresinde gösteriliyor |

---

## Kendini test et
1. Neden renkli görüntü yerine gri görüntüyle çalışıyoruz?
2. Blur adımını atlasaydık threshold sonucunda ne görürdük?
3. Normal threshold yerine neden adaptive threshold seçtik?
4. `THRESH_BINARY_INV` yerine `THRESH_BINARY` yazsaydık ne olurdu?

<details><summary>Cevaplar</summary>

1. Arabanın rengi bizim için önemsiz. Gri görüntüde piksel başına 1 değer var, işlem daha hızlı.
2. Boş asfaltta bile çok sayıda küçük beyaz nokta (gürültü) görürdük ve boş yerler dolu sanılabilirdi.
3. Işık otoparkın her yerinde aynı değil. Adaptive threshold her bölgeye kendi sınırını uygular.
4. Renkler ters dönerdi: düz alanlar beyaz, detaylar siyah olurdu. Beyaz saymak artık anlamsız olurdu.
</details>

## 3. haftada ne yapacağız?
Her park yerinin içindeki beyaz pikselleri sayacağız. Sayı bir sınırdan büyükse o yer dolu, değilse boş diyeceğiz ve park yerlerini kırmızı/yeşil boyayacağız.
