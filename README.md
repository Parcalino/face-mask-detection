# Real-Time Face Mask Detection

Interactive Streamlit app for this data science assignment.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Notebook

The project notebook is included in this repository.
## Streamlit arayüzünü yerelde çalıştırma

Bu klasörde `app.py` uygulama dosyası, `requirements.txt` gerekli Python paketleri ve notebook çalışma adımları bulunur. Proje klasöründe terminal açıp çalıştır:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Komut çalışınca terminalde görünen yerel adresi tarayıcıda aç. Kaydedilmiş model kullanan uygulamalarda ilgili `.joblib` veya `.keras` dosyası proje klasöründe bulunmalıdır.

## Streamlit Community Cloud'a yayımlama

1. Bu proje klasörünün içeriğini ayrı bir GitHub deposunun köküne yükle.
2. Streamlit Community Cloud'da **Create app** seçip bu depoyu, `main` dalını ve `app.py` dosyasını belirt.
3. **Deploy** ile uygulamayı başlat. İlk açılışta paket veya model indirmesi nedeniyle bekleme olabilir.

Büyük TensorFlow/PyTorch modelleri ücretsiz bulut kaynak sınırlarına takılabilir. Yayına almadan önce uygulamayı yerelde çalıştırıp sonucu kontrol et.



## Live app

[Open the Face Mask Detection app](https://parcalino-face-mask-detection.streamlit.app/)
