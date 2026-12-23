# 3. Hafta Notları: Dolu/Boş Kararı ve Renkli Gösterim

## Bu hafta ne yaptık?

1. Her park yerini görüntüden kesip sadece onun içine bakmayı öğrendik (`crop_spot` + maske).
2. Park yerinin içindeki beyaz pikselleri saydık (`count_white`).
3. Sayıya göre dolu/boş kararı verdik (`is_full`, sınır = 3000).
4. Dolu yerleri kırmızı, boşları yeşil çizdik ve ekrana boş yer sayısını yazdık.

1. haftada otoparkın çizgilerini boyamıştık. Bu hafta otoparka görevliyi işe aldık: her yere tek tek bakıp "dolu" ya da "boş" diyor.

---

## Temel kavramlar

### 1. `crop_spot`: park yerini kesmek ve şablon hazırlamak
```python
pts = np.array(points, dtype=np.int32)
x, y, w, h = cv2.boundingRect(pts)
crop = frame[y:y + h, x:x + w]
mask = np.zeros((h, w), dtype=np.uint8)
cv2.fillPoly(mask, [pts - [x, y]], 255)
```
- `np.array(..., int32)`: JSON'dan gelen düz listeyi OpenCV'nin anladığı NumPy dizisine çevirir. Koordinatlar tam sayı olmalı.
- `boundingRect`: yamuk park yerini içine alan **en küçük düz dikdörtgeni** bulur (yamuk kurabiyeyi koyduğumuz kutu).
- `frame[y:y+h, x:x+w]`: o kutuyu keser. **Önce y (satır), sonra x (sütun)** yazılır, çünkü NumPy görüntüyü satır-sütun sırasıyla tutar.
- `np.zeros(...)`: kutu boyutunda tamamen siyah bir şablon.
- `fillPoly(..., 255)`: şablonun içine park yerini beyaz olarak boyar.
- `pts - [x, y]`: köşe koordinatları büyük görüntüye göre yazılmıştı. Kutunun içinde sol üst köşe artık (0, 0). Bu yüzden her noktadan kutunun başlangıcını çıkarıyoruz. Bu satır olmasaydı şablon yanlış yere, büyük ihtimalle kutunun dışına çizilirdi.

### 2. `count_white`: sadece park yerinin içindeki beyazları saymak
```python
crop, mask = crop_spot(binary, points)
inside = cv2.bitwise_and(crop, crop, mask=mask)
return cv2.countNonZero(inside)
```
- `bitwise_and(..., mask=mask)`: şablonun beyaz olduğu yerde görüntü kalır, siyah olduğu yerde sıfırlanır. Kartona park yeri şeklinde delik açıp fotoğrafın üstüne koymak gibi.
- Maske neden gerekli? Kutunun köşelerinde komşu park yerinden taşan parçalar olabilir. Maske olmasaydı komşu arabanın pikselleri de sayılır ve boş bir yer dolu görünebilirdi.
- `countNonZero`: 0 olmayan, yani beyaz pikselleri sayar.

### 3. `is_full` ve 3000 sınırı
```python
def is_full(count):
    return count > config.FULL_THRESHOLD   # 3000
```
Sınırı tahminle değil, ölçerek seçtik. Her park yerinin sayısını ekrana yazdırıp izledik:
- Boş yerler: yaklaşık **2500**
- En düşük dolu yer: yaklaşık **3500**

3000 ikisinin arasında kalıyor, iki tarafa da ~500'lük pay bırakıyor. Sınırı `config.py`'ye koyduk ki değiştirmek gerekirse tek bir yere dokunalım.

**Dikkat:** Bu sınır bizim örnek videomuz için geçerli. Farklı bir kamera, farklı bir park yeri boyutu ya da farklı bir ışık sınırı değiştirir. 5. haftada bunu otomatik hale getireceğiz.

### 4. `main.py` döngüsü: her park yerine tek tek bakmak
```python
free = 0
for pts in spots:
    count = count_white(binary, pts)
    if is_full(count):
        color = config.COLOR_FULL       # kırmızı
    else:
        color = config.COLOR_FREE       # yeşil
        free = free + 1
    polygon = np.array(pts, dtype=np.int32)
    cv2.polylines(output, [polygon], True, color, 3)
    x, y = pts[0]
    cv2.putText(output, str(count), (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
```
- `free = 0`: her karede sayaç sıfırdan başlar. Döngünün dışında olması önemli. İçinde olsaydı her park yerinde sıfırlanırdı.
- `for pts in spots`: park yerlerini tek tek gezer. Görevli sırayla her yerin önünden geçiyor gibi.
- `if / else`: doluysa kırmızı seçilir, boşsa yeşil seçilir ve sayaç 1 artar.
- `polylines(..., True, color, 3)`: park yerini seçilen renkle, 3 piksel kalınlığında çizer. `True` şeklin kapalı olacağını söyler.
- `pts[0]`: park yerinin ilk köşesi. Beyaz piksel sayısını o köşenin biraz üstüne (`y - 10`) yazıyoruz. Sınırı ayarlarken bu sayıları izlemek çok işe yaradı.
- Döngü bitince ekrana `Free: 3/7` gibi boş yer sayısı yazılır.

**Renk notu:** OpenCV BGR kullanır. Kırmızı `(0, 0, 255)`, yeşil `(0, 255, 0)`.

---

## Değişen dosyalar

| Dosya | Ne değişti? |
|---|---|
| `src/occupancy.py` | Yeni dosya: `count_white`, `is_full` |
| `src/config.py` | `FULL_THRESHOLD = 3000`, `COLOR_FULL`, `COLOR_FREE` eklendi |
| `src/spots.py` | `crop_spot` artık kullanılıyor |
| `main.py` | Park yerleri dolu/boş durumuna göre renkleniyor, boş yer sayacı eklendi |

---

## Kendini test et
1. Maske kullanmadan sadece `crop` içindeki beyazları saysaydık ne olurdu?
2. `frame[y:y + h, x:x + w]` satırında neden önce `y` yazılıyor?
3. `free = 0` satırını `for` döngüsünün içine taşısaydık ekranda ne görürdük?
4. Bir park yerinin sayısı 2900 çıkıyor ama içinde araba var. Ne yapardın?

<details><summary>Cevaplar</summary>

1. Kutunun köşelerine taşan komşu park yeri pikselleri de sayılırdı. Boş bir yer dolu görünebilirdi.
2. NumPy görüntüyü satır (y) ve sütun (x) sırasıyla tutar.
3. Sayaç her park yerinde sıfırlanırdı. Ekranda en fazla 1 boş yer görünürdü.
4. Önce diğer yerlerin sayılarına bakardım. Sınırı düşürmek bu yeri düzeltebilir ama boş yerleri dolu gösterebilir. Bu, tek bir sabit sınırın zayıf noktası. 4. haftada doğruluk ölçümüyle bu hataları sayacağız.
</details>

## 4. haftada ne yapacağız?
Sistemin ne kadar doğru çalıştığını ölçeceğiz: birkaç kareyi elle etiketleyip programın kararlarıyla karşılaştıracağız. Ayrıca kararların kareden kareye titremesini azaltacağız ve FPS ölçümünü tamamlayacağız.
