# Karesel Ölçeklemenin Ötesi: Verimli Transformer Mimarileri ve Halefleri Üzerine Bir Rapor (2022-2025)

Uzman Notu: Bu rapor, yapay zeka ve makine öğrenmesi alanında ileri düzeyde teknik bilgiye sahip araştırmacılar, lisansüstü öğrenciler ve endüstri profesyonelleri için hazırlanmıştır. Rapor, 2021-2022 dönemine ait verimli Transformer mimarileri taksonomisini bir başlangıç noktası olarak kabul etmekte ve o tarihten 2025 yılına kadar literatüre kazandırılan temel yenilikleri, bu taksonomi çerçevesinde analiz ederek sunmaktadır. Raporun amacı, standart Transformer modelinin karesel karmaşıklık darboğazını aşmaya yönelik geliştirilen yeni nesil mimarileri, temel mekanizmalarını ve birbirleriyle olan ilişkilerini derinlemesine incelemektir.

## Giriş

Standart Transformer mimarisi 1, doğal dil işleme başta olmak üzere birçok alanda devrim yaratmış olsa da, temel bir kısıtlamaya sahiptir: öz-dikkat (self-attention) mekanizmasının, girdi dizisi uzunluğu (
N) ile karesel (O(N2)) orantılı bir hesaplama ve bellek karmaşıklığına sahip olması.2 Bu karesel darboğaz, modellerin çok uzun dizileri (örneğin, kitaplar, yüksek çözünürlüklü görseller, genomik veriler) işlemesini pratik olarak imkansız hale getirmektedir.
Bu rapora temel teşkil eden ve 2022 civarındaki durumu özetleyen taksonomi diyagramı, bu soruna yönelik ilk nesil çözümleri başarılı bir şekilde kümelendirmektedir. Bu ilk dalga yaklaşımlar, genellikle dikkat matrisini seyreltik (sparse), düşük-rütbeli (low-rank) veya çekirdek (kernel) tabanlı yöntemlerle yaklaşık olarak hesaplamaya odaklanmıştır.
Ancak 2022 sonrası dönem, verimli dizi modellemesinde üç temel paradigma kaymasına tanıklık etmiştir. Bu rapor, bu üç ana eksen etrafında yapılandırılmıştır:
Tekrarlamalı Mimarilerin Rönesansı: Dikkat mekanizmasını sadece yaklaştırmak yerine, onu tamamen değiştirmeyi hedefleyen ve klasik kontrol teorisinden ilham alan Durum-Uzay Modelleri (State-Space Models - SSMs) gibi temelden farklı, tekrarlamalı (recurrent) mimarilerin yükselişi. Bu modeller, doğrusal zamanlı karmaşıklık ve sabit zamanlı çıkarım vaat etmektedir.6
Donanım-Yazılım Ortak Tasarımı: Verimliliğin artık sadece algoritmik bir sorun olmadığının anlaşılması. Özellikle GPU bellek hiyerarşisinin (yavaş HBM ve hızlı SRAM) farkında olarak tasarlanan FlashAttention gibi algoritmalar, tam dikkat (exact attention) mekanizmasını dahi önemli ölçüde hızlandırarak, yaklaşımın verimliliğe giden tek yol olmadığını kanıtlamıştır.4
Paradigmaların Sentezi: En güncel ve güçlü modellerin, saf bir mimari yaklaşımı benimsemek yerine, Transformer (dikkat), SSM (Mamba) ve seyreltiklik (Mixture-of-Experts) gibi farklı paradigmaların en iyi yönlerini stratejik olarak birleştiren hibrit yapılar olması. Bu sentez, performans ve verimlilik arasında yeni bir Pareto sınırı oluşturmaktadır.9
Bu rapor, bu yeni paradigmaları derinlemesine inceleyecek, temel mekanizmalarını açıklayacak ve son olarak bu yenilikçi çalışmaları, sunulan orijinal taksonomi çerçevesinde sınıflandırarak güncel bir perspektif sunacaktır.

## Bölüm 1: Tekrarlamalı Mimarilerin Rönesansı - Transformer Halefleri Olarak Durum-Uzay Modelleri

Transformer paradigmasından en önemli kopuşu temsil eden Durum-Uzay Modelleri (SSM'ler), verimlilik için tekrarlamalı mekanizmaları yeniden gündeme getirmiştir. Bu modeller, Transformer'ların uzun menzilli bağımlılık modelleme yeteneklerini korumayı hedeflerken, doğrusal zamanlı karmaşıklığa ulaşmak için bir tekrarlamalı durum (recurrent state) kavramını kullanır.

### 1.1 Mamba: Seçici Durum-Uzayları ve Donanım Odaklı Taramalar

Temel Mekanizma: Mamba, Yapılandırılmış Durum-Uzay (S4) modelinin üzerine inşa edilmiş olup, kritik bir yenilik sunar: bir seçim mekanizması (selection mechanism).6 Durum geçiş matrislerinin (
A,B,C) zamanla değişmediği önceki SSM'lerin aksine, Mamba bu matrisleri girdiye bağımlı hale getirir. Bu, modelin dikkat mekanizmasının karesel maliyeti olmadan, girdi dizisinin önemli veya önemsiz kısımlarına seçici olarak odaklanmasına veya bunları göz ardı etmesine olanak tanır ve böylece içeriğe dayalı akıl yürütmeyi taklit eder.6
Donanım Odaklı Algoritma: Bu girdiye bağımlılık, eski SSM'lerin verimli evrişim (convolution) operasyonlarını (FFT kullanarak) kullanmasını sağlayan zamanla değişmezlik (time-invariance) özelliğini bozar. Bu sorunu aşmak için Mamba'nın geliştiricileri, tekrarlamayı bir tarama (scan) operasyonu kullanarak hesaplayan, donanım odaklı paralel bir algoritma tasarlamışlardır. Bu algoritma, yavaş GPU HBM (High Bandwidth Memory) ile hızlı çip üstü SRAM arasındaki G/Ç (I/O) işlemlerini en aza indirmek için optimize edilmiştir; bu ilke aynı zamanda FlashAttention'ın da merkezinde yer alır.6 Bu özellik, Mamba'yı donanım-yazılım ortak tasarımının en önemli örneklerinden biri yapmaktadır.
Mimari ve Performans: Mamba blokları, hem dikkat hem de MLP bloklarının yerini alarak daha basit ve homojen bir mimari oluşturur.6 Dizi uzunluğunda doğrusal ölçeklenme sağlar ve benzer boyuttaki Transformer'lara göre 5 kata kadar daha yüksek çıkarım verimi sunar.6 Dil, ses ve genomik gibi son derece uzun dizilere sahip alanlarda en son teknoloji performansı göstermiştir.6 Mistral AI gibi öncü kuruluşlar da kod üretimi için Codestral Mamba gibi Mamba tabanlı modeller yayınlamıştır.18

### 1.2 Retentive Network (RetNet): Tekrarlama ve Paralelliği Açık Bir Sönümleme ile Birleştirme

Temel Mekanizma: RetNet, ikili bir formülasyona sahip olan tutma mekanizmasını (retention mechanism) tanıtır. Bu mekanizma, verimli ve paralelleştirilebilir eğitim için bir paralel temsil (Transformer gibi) ve düşük maliyetli, O(1) karmaşıklığında çıkarım için bir tekrarlamalı temsil (RNN gibi) şeklinde ifade edilebilir.19 Bu ikilik, mimarisinin anahtarıdır.
Açık Sönümleme (Explicit Decay): Standart dikkatin öğrenilmiş, veriye bağlı ağırlıklandırmasından temel bir farkı, formülasyonunda göreceli mesafeye dayalı açık, üstel bir sönümleme faktörü içermesidir.20 Bu, daha uzaktaki jetonların daha az ilgili olduğu yönündeki tümevarımsal önyargıyı (inductive bias) doğrudan modele kodlar. Bu sönümleme, göreceli konum kodlamaları (xPos) ile birleştirilir.20
Performans: RetNet, önemli ölçüde daha hızlı çıkarım ve azaltılmış bellek kullanımı sunarken Transformer'larla karşılaştırılabilir performans elde ettiğini iddia ederek kendisini güçlü bir halef olarak konumlandırmaktadır.19

### 1.3 RWKV: RNN'leri Doğrusal Dikkat ile Yeniden Keşfetme

Temel Mekanizma: RWKV (Receptance Weighted Key Value), RNN'lerin ve Transformer'ların özelliklerini birleştiren bir mimaridir.23 Temelde bir RNN'dir, ancak formülasyonu bir doğrusal dikkat mekanizmasından türetilmiştir. Bu, paralel bir "Transformer modunda" eğitilmesine ve son derece verimli bir "RNN modunda" çıkarım için konuşlandırılmasına olanak tanır.23
Zaman-Karıştırma ve Kanal-Karıştırma: Mimari, time-mix ve channel-mix bloklarının dönüşümlü olarak kullanılmasından oluşur. time-mix bloğu, doğrusal dikkat/tekrarlamalı sihrin gerçekleştiği yerdir ve dört anahtar parametre kullanır: Alıcılık (Receptance - R), Ağırlık (Weight - W, bir sönümleme terimi), Anahtar (Key - K) ve Değer (Value - V).25
channel-mix bloğu ise standart bir ileri beslemeli ağdır.
Evrim ve Ölçeklenebilirlik: Mimari, v1'den v6'ya kadar çeşitli sürümlerle evrimleşmiştir; v5, kapasiteyi artırmak için çok-başlı, matris değerli durumları tanıtmıştır.25 14 milyar parametreye kadar ölçeklendirilmiş olması, büyük bir dil modeli mimarisi olarak yaşayabilirliğini göstermektedir.23

### 1.4 Karşılaştırmalı Analiz: SSM'lerde Geri Çağırma ve Verimlilik İkilemi

Son araştırmalardan ortaya çıkan kritik ve incelikli bir nokta, SSM'lerin verimliliği ile kesin bilgi geri çağırma veya "ilişkisel geri çağırma" (associative recall) gerektiren görevleri yerine getirme yetenekleri arasındaki ödünleşimdir. Bağlam penceresindeki her bir jetona doğrudan dikkat edebilen Transformer'lar, bağlam pencerelerini etkili bir şekilde bir karalama defteri veya kısa süreli bellek olarak kullanabilir ve "kopyalama" görevlerinde üstün performans gösterirler.15
Bu durumun arkasındaki mantık şu şekilde özetlenebilir:
SSM'ler (Mamba, RWKV vb.), bir dizinin tüm geçmişini sabit boyutlu bir durum (ht​) içine sıkıştırarak doğrusal karmaşıklık elde eder.27
Bu sıkıştırma doğası gereği kayıplıdır. Keyfi uzunlukta bir diziyi, bilgi kaybı olmadan sonlu boyutlu bir durumda saklamak matematiksel olarak imkansızdır.26
Buna karşılık Transformer'lar, çıkarım için bağlamı sıkıştırmaz; dizi uzunluğuyla doğrusal olarak büyüyen bir KV önbelleği tutarlar, bu da geçmiş jetonlara doğrudan, sıkıştırılmamış erişim sağlar.15
Bu nedenle, "10.000 jeton öncesindeki bu bilgiyi bul ve kopyala" gibi görevlerde (örneğin, telefon rehberi arama, çoklu belge Soru-Cevap), Transformer'lar temel bir mimari avantaja sahiptir.
Bu teorik boşluk, ampirik olarak da doğrulanmıştır. Birden fazla kaynak 10, Mamba ve diğer SSM'lerin, standart karmaşıklık (perplexity) metriklerinde Transformer'larla eşleşseler veya onları geçseler bile, çoklu-atış (multi-shot) MMLU ve sentetik kopyalama görevleri gibi geri çağırma-yoğun kıyaslamalarda Transformer'lardan daha düşük performans gösterdiğini ortaya koymuştur.
Based mimarisi, tam da bu bulguya bir yanıt olarak tasarlanmıştır. Küresel bağlam için basit bir doğrusal dikkat mekanizmasını, yerel ve kesin geri çağırma için küçük bir kayan pencere dikkatiyle birleştirir ve geri çağırma-yoğun görevlerde Mamba'dan daha iyi performans gösterirken yüksek verimliliği korur.31 Bu, saf SSM'lerin geri çağırma konusunda zorlandığı fikrini daha da doğrulamaktadır.

## Bölüm 2: Çekirdeği Optimize Etme - Dikkat ve Ayrıştırılmış Operatörlerde Yeni Ufuklar

Bu bölüm, tekrarlamalı bir yapı benimsemeyen, bunun yerine çekirdek dikkat mekanizmasını optimize etmeye veya onu alternatif, tekrarlamalı olmayan alt-karesel operatörlerle değiştirmeye odaklanan yenilikleri ele almaktadır.

### 2.1 FlashAttention: Donanım Odaklı G/Ç ile Tam Dikkat

Temel Mekanizma: FlashAttention bir yaklaşım değildir; tam dikkati hesaplar, ancak bunu çok daha hızlı ve dizi uzunluğuna göre karesel yerine doğrusal bellek kullanımıyla yapar.2 Verimliliği,
G/Ç-farkındalığından (IO-aware) gelir; yavaş GPU HBM ile çok daha hızlı çip üstü SRAM arasındaki yavaş veri transferlerini en aza indirmek için özel olarak tasarlanmıştır.2
Döşeme (Tiling) ve Çekirdek Birleştirme (Kernel Fusion): Bunu, tüm dikkat işlemlerini (Q-K çarpımı, softmax, P-V çarpımı) tek bir GPU çekirdeğinde birleştirerek başarır. Hızlı SRAM'e Q, K ve V'nin küçük bloklarını yüklediği, o blok için dikkati hesapladığı ve son çıktı bloğunu HBM'ye geri yazdığı döşeme tekniğini kullanır. En önemlisi, karesel bellek maliyetinin kaynağı olan tam N×N dikkat matrisini HBM'de hiçbir zaman somutlaştırmaktan kaçınır.2 Geriye doğru geçiş (backward pass) sırasında dikkat matrisini anında yeniden hesaplamak için softmax normalleştirme istatistikleri saklanır.
Evrim ve Etki: FlashAttention-2 ve FlashAttention-3, dizi uzunluğu üzerinden paralelleştirme ve NVIDIA'nın Hopper mimarisi gibi daha yeni GPU'ların donanım özelliklerinden (örneğin, asenkron tensör çekirdekleri, FP8 desteği) yararlanarak bunu daha da optimize eder ve donanım kullanımını en üst düzeye çıkarır.34 FlashAttention, yüksek performanslı Transformer'ların eğitimi ve sunumu için fiili standart haline gelmiştir.

### 2.2 Hyena: Kapılı Uzun Evrişimlerle Alt-Karesel Dikkat Değişimi

Temel Mekanizma: Hyena operatörü, dikkat mekanizmasını, örtük olarak parametrelendirilmiş uzun evrişimler ve veriye dayalı kapılama (gating) ile oluşturulmuş alt-karesel bir ilkel (primitive) ile değiştirir.37
Küresel Bağlam için Uzun Evrişimler: Uzak jetonları ilişkilendirme yeteneğini taklit ederek küresel bir alıcı alan (receptive field) elde etmek için uzun evrişimler kullanır. Büyük bir açık çekirdeğin (explicit kernel) devasa parametre maliyetinden kaçınmak için, evrişim filtresi küçük bir ileri beslemeli ağ ("Hyena Filtresi") tarafından örtük olarak parametrelendirilir.37 Bu evrişimler, Hızlı Fourier Dönüşümü (FFT) kullanılarak
O(NlogN) zamanda verimli bir şekilde hesaplanır.
Veri Bağımlılığı için Kapılama: Girdinin projeksiyonları ile eleman bazında kapılama (çarpma), dikkati bu kadar güçlü kılan veri bağımlılığını sağlar ve operatörün davranışının girdi dizisine göre değişmesine olanak tanır.37
Performans: Hyena'nın dil modelleme görevlerinde dikkat ile kalite farkını kapattığı ve DNA dizisi modelleme gibi alanlarda en son teknoloji sonuçlar elde ettiği gösterilmiştir.37

### 2.3 Monarch Mixer (M2): Evrensel bir Alt-Karesel İlkel

Temel Mekanizma: M2, radikal bir basitleştirme önerir: Bir Transformer'daki hem dikkat bloğunu hem de MLP bloğunu, Monarch matrislerine dayalı tek, evrensel bir ilkel ile değiştirmek.3
Monarch Matrisleri: Bunlar, FFT'yi genelleştiren ve alt-karesel karmaşıklıkla (örneğin, O(NN​) veya O(NlogN)) hesaplanabilen yapılandırılmış bir matris sınıfıdır.3 Blok-köşegen matrislerin çarpımları olarak parametrelendirilirler ve modern donanımda standart GEMM (matris çarpımı) işlemleri kullanılarak hesaplanmaları oldukça verimlidir.
Evrensel Karıştırma: M2 mimarisi, bilgiyi önce dizi boyutu boyunca (dikkatin yerini alarak) ve sonra model boyutu boyunca (MLP'nin yerini alarak) karıştırmak için Monarch matris çarpanlarını uygular.40 Bu, tek bir verimli ilkelin, daha az parametreyle BERT ve ViT kalitesine ulaşan yüksek performanslı modeller oluşturmak için yeterli olabileceğini göstermektedir.3

## Bölüm 3: Paradigmaların Sentezi - Hibrit Modeller ve Çıkarım Optimizasyonu

Bu bölüm, yeni bir son teknoloji seviyesine ulaşmak için farklı mimari paradigmaları birleştirme eğilimini ve tamamen çıkarım verimliliğine odaklanan tamamlayıcı yenilikleri ele almaktadır.

### 3.1 Jamba: Transformer, Mamba ve Mixture-of-Experts (MoE) Hibriti

Temel Mekanizma: Jamba, özünde bir hibrit modeldir. Mimarisi, Transformer (dikkat) katmanları ile Mamba (SSM) katmanlarının bloklarını açıkça iç içe geçirir.9 Bunun üzerine, herhangi bir jeton için yalnızca bir alt kümenin (ileri beslemeli ağlar) etkinleştirildiği bir seyreltiklik biçimi olan
Mixture-of-Experts (MoE) katmanlarını dahil eder.
Tüm Dünyaların En İyisi: Jamba, Bölüm 1.4'te tartışılan "Geri Çağırma ve Verimlilik" ikilemine doğrudan mimari bir yanıttır.
Problem 1: Transformer'lar harika geri çağırma yeteneğine sahiptir, ancak KV önbelleği nedeniyle uzun bağlamlar için verimsizdir.9
Problem 2: Mamba, uzun bağlamlar için son derece verimlidir, ancak yüksek sadakatli geri çağırmada zorlanır.10
Problem 3: Modelleri devasa parametre sayılarına ölçeklendirmek hesaplama açısından pahalıdır. MoE, aktif parametreleri düşük tutarken toplam parametreleri artırarak bu sorunu çözer.44
Çözüm (Jamba): Hepsini birleştir. Kesin geri çağırma gerektiren görevleri yerine getirmek için belirli bir oranda dikkat katmanı kullan. Uzun menzilli bağlamı verimli bir şekilde işlemek için çoğunlukla Mamba katmanlarını kullan. Çıkarım maliyetinde orantılı bir artış olmaksızın model kapasitesini ölçeklendirmek için MoE kullan.9
Performans: Bu hibrit tasarım, Jamba'nın en son teknoloji performansı elde etmesine, çok uzun bağlam pencerelerini (256K jeton) desteklemesine ve yüksek verim ile yönetilebilir bir bellek ayak izini korumasına olanak tanır, bu da onu kurumsal uygulamalar için ideal kılar.43

### 3.2 PagedAttention: KV Önbellek Yönetiminde Tamamlayıcı Bir Devrim

Temel Mekanizma: PagedAttention yeni bir model mimarisi değil, LLM'lerin sunum verimliliğini önemli ölçüde artıran bir çıkarım optimizasyon algoritmasıdır. KV önbelleğinin bellek darboğazını ele alır.48 İşletim sistemlerindeki sanal bellek ve sayfalama (paging) kavramlarından esinlenerek, KV önbelleğini
bitişik olmayan bellekte saklanan sabit boyutlu "sayfalara" veya bloklara böler.50
Faydaları:
Azaltılmış Bellek İsrafı: Standart sistemler, KV önbelleği için büyük, bitişik bir bellek bloğu önceden ayırır, bu da önemli ölçüde iç ve dış parçalanmaya (fragmentation) yol açar. PagedAttention, blokları talep üzerine tahsis ederek neredeyse en uygun bellek kullanımını sağlar.48
Verimli Paylaşım: Karmaşık kod çözme stratejileri için verimli bellek paylaşımını mümkün kılar. Örneğin, bir istemden birden fazla çıktı dizisinin üretildiği paralel örneklemede, paylaşılan istem için KV önbelleği aynı fiziksel sayfa setiyle temsil edilebilir ve yeni jetonlar için bir yazma anında kopyalama (copy-on-write) mekanizması kullanılır. Bu, bellek yükünü önemli ölçüde azaltır.48
Etki: PagedAttention, verimi 2-4 kat veya daha fazla artırdığı gösterilen popüler vLLM çıkarım sunucusunun arkasındaki temel teknolojidir.50 Varlığı, mimari maliyetlerine rağmen Transformer'ların üretim ortamlarında rekabetçi ve baskın kalmasının önemli bir nedenidir.

## Bölüm 4: Yeni Mimarilerin 2022 Taksonomisi İçinde Sınıflandırılması

Bu bölüm, kullanıcı talebini doğrudan ele alarak önce yeni mimarileri listeler ve ardından bunları sağlanan diyagrama göre sınıflandırır.

### 4.1 Yeni Verimli Mimarilerin Listesi (2021 Sonrası)

FlashAttention (ve halefleri FlashAttention-2, -3)
Açıklama: Tam dikkati hesaplamak için G/Ç-farkında bir algoritmadır. Dikkat işlemlerini tek bir GPU çekirdeğinde birleştirerek ve yavaş HBM ile hızlı SRAM arasındaki veri hareketini en aza indirmek için döşeme kullanarak önemli hızlanmalar ve doğrusal bellek kullanımı sağlar. Dikkat matrisini yaklaştırmaz.2
Akademik Makale: [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) (Dao et al., 2022)
Mamba (ve halefi Mamba-2)
Açıklama: Durum geçişlerini girdiye bağımlı hale getiren bir seçim mekanizması sunan bir Durum-Uzay Modelidir (SSM). Bu, içeriğe dayalı akıl yürütme yapmasını sağlar. Verimli hesaplama için donanım odaklı bir paralel tarama algoritması kullanır, eğitimde doğrusal zamanlı karmaşıklık ve otoregresif çıkarımda sabit zamanlı karmaşıklık elde eder.6
Akademik Makale:(https://arxiv.org/abs/2312.00752) (Gu & Dao, 2023)
Retentive Network (RetNet)
Açıklama: İkili bir formülasyona sahip "tutma" mekanizmasına sahip bir mimaridir: verimli eğitim için paralel bir temsil ve verimli O(1) çıkarım için tekrarlamalı bir temsil. Göreceli mesafeye dayalı açık bir üstel sönümleme içerir.19
Akademik Makale:(https://arxiv.org/abs/2307.08621) (Sun et al., 2023)
RWKV (Receptance Weighted Key Value)
Açıklama: Transformer'ların paralelleştirilebilir eğitimini RNN'lerin verimli çıkarımıyla birleştiren yeni bir mimaridir. Bir tekrarlama olarak ifade edilebilen ve hesaplanabilen doğrusal bir dikkat formülasyonuna dayalı bir zaman-karıştırma bloğu kullanır.23
Akademik Makale:(https://arxiv.org/abs/2305.13048) (Peng et al., 2023)
Hyena
Açıklama: Dikkat operatörünü, örtük olarak parametrelendirilmiş uzun evrişimler (FFT ile hesaplanan) ve veriye dayalı çarpımsal kapılamadan oluşturulmuş alt-karesel bir ilkel ile değiştiren, dikkatsiz bir mimaridir.37
Akademik Makale:(https://arxiv.org/abs/2302.10866) (Poli et al., 2023)
Monarch Mixer (M2)
Açıklama: Hem dikkat hem de MLP katmanlarını tek bir alt-karesel ilkel ile değiştiren bir mimaridir: Monarch matrisleri. Bu yapılandırılmış matrisler FFT'yi genelleştirir ve bilgiyi hem dizi hem de model boyutları boyunca karıştırmak için kullanılır.3
Akademik Makale:(https://arxiv.org/abs/2310.12109) (Fu et al., 2023)
Jamba
Açıklama: Performans, verimlilik ve uzun bağlam yeteneğini dengelemek için Transformer (dikkat), Mamba (SSM) ve Mixture-of-Experts (MoE) katmanlarının bloklarını iç içe geçiren hibrit bir mimaridir.9
Akademik Makale:(https://arxiv.org/abs/2403.19887) (Lieber et al., 2024)
PagedAttention
Açıklama: Bir model mimarisi değil, tamamlayıcı bir çıkarım optimizasyon tekniğidir. KV önbelleğini bitişik olmayan bellek "sayfalarında" yönetir, parçalanmayı azaltır ve verimli paylaşımı mümkün kılarak sunum verimini önemli ölçüde artırır.48
Akademik Makale:(https://arxiv.org/abs/2309.06180) (Kwon et al., 2023)

### 4.2 Sağlanan Taksonomi İçinde Sınıflandırma

2022 taksonomisi, dikkat matrisini yaklaştırmaya yönelik algoritmik yaklaşımları etkili bir şekilde yakalamaktadır. Ancak, en son modeller bu kategorilerin sınırlarını bulanıklaştırmakta ve yeni, dikey bir verimlilik ekseni sunmaktadır: Donanım/Sistem Seviyesi Optimizasyon. FlashAttention ve Mamba gibi modeller, hızlarını sadece üst düzey algoritmalarından değil, aynı zamanda GPU bellek hiyerarşisinin farkında olan alt düzey uygulamalarından almaktadır. Bu, 2022 haritasında birincil bir değerlendirme kriteri değildi. Aşağıdaki sınıflandırma, bu yeni gerçekliği yansıtarak yapılmıştır.

**Recurrence (Tekrarlama)**

Bu küme, basit tekrarlamadan (Transformer-XL) son derece sofistike Durum-Uzay Modellerine doğru en dramatik evrimi yaşamıştır.
Mamba / Mamba-2: Birincil sınıflandırması Recurrence'dır. Temelde, dizileri bir gizli durum aracılığıyla adım adım işleyen tekrarlamalı bir modeldir. Ana yeniliği olan seçici tarama, tekrarlamalı güncellemeyi girdiye bağımlı hale getirir.
Retentive Network (RetNet): Yine Recurrence kümesine aittir. Ana özelliği, verimli çıkarım için kullanılan tekrarlamalı formu ile ikili tekrarlamalı/paralel temsilidir.
RWKV: Recurrence kümesine aittir. Çıkarım sırasında bir RNN olarak işlev görecek şekilde açıkça tasarlanmıştır. Tekrarlamalı doğası, doğrusal dikkat formülasyonundan türetilmiştir, bu da onu Low-Rank / Kernels kategorisine güçlü bir şekilde bağlar.
Jamba: Recurrence ve Sparse kesişiminde yer alır. Açıkça Mamba blokları (Recurrence) ve MoE katmanları (Sparsity, Switch Transformer'a benzer şekilde) içeren hibrit bir modeldir.

**Memory / Downsampling (Bellek / Alt Örnekleme)**

Bu küme, sadece jetonları alt örneklemek yerine bellek erişimini sistem düzeyinde optimize eden yeni donanım odaklı yaklaşımlarla yeniden tanımlanmıştır.
FlashAttention: Bu kategoriye en uygun olanıdır. Jetonları alt örneklemese de, tüm amacı N2 dikkat matrisinin HBM'de somutlaştırılmasını önleyerek "bellek verimli" olmaktır ve temel olarak bellek G/Ç modelini değiştirir.
PagedAttention: Bu da buraya uyar. Çıkarım sırasında KV önbelleği için saf bir bellek yönetimi tekniğidir ve bellek israfını azaltıp verimli paylaşımı sağlamak için tasarlanmıştır.

**Fixed/Factorized/Random Patterns (Sabit/Ayrıştırılmış/Rastgele Desenler)**

Daha önce sabit veya basit ayrıştırılmış desenler kullanan yöntemleri içeren bu küme, şimdi daha karmaşık, örtük olarak tanımlanmış operatörleri içermektedir.
Hyena: Birincil kategorisi budur. Hyena'nın çekirdeği, bir tür sabit desenli operatör (özellikle bir Toeplitz matrisi) olan uzun evrişimlerin kullanılmasıdır. Filtreler örtük olarak parametrelendirilmiştir, ancak operatörün kendisi bir evrişimdir. Kapılama mekanizması, onu Learnable Patterns'e bağlayan veriye bağlı bir tat katmaktadır.
Monarch Mixer (M2): Birincil sınıflandırması budur. Tamamen, FFT'yi genelleştiren ve belirli bir tür etkileyici, ayrıştırılmış matris yapısı olan Monarch matrisleri üzerine kurulmuştur.

**Sparse (Seyreltik)**

Bu küme, şimdi FFN katmanlarındaki hesaplamayı seyreltikleştiren Mixture-of-Experts (MoE) paradigması tarafından domine edilmektedir.
Jamba: Hibrit bir model olarak, MoE katmanlarını açıkça kullanması nedeniyle buraya aittir ve bu da onu Switch Transformer'daki fikirlerin doğrudan bir evrimi yapar.
Block-Sparse FlashAttention: Orijinal FlashAttention makalesinde önerilen ve dikkati yalnızca dikkat matrisinin belirli bloklarında hesaplayan bir varyanttır. Bu varyant, Sparse ve Memory / Downsampling kesişimine mükemmel bir şekilde uyar.2

**Low-Rank / Kernels (Düşük Rütbeli / Çekirdekler)**

Bu kategori, temel olarak doğrusal dikkati kullanan yeni modellerle geçerliliğini korumaktadır.
RWKV: Tekrarlamalı formülasyonu matematiksel olarak belirli bir tür doğrusal dikkate (çekirdek tabanlı bir yöntem) eşdeğer olduğu için burada güçlü bir ikincil bağlantısı vardır.
Based: Bu mimari (ana listede olmasa da önemli bir gelişme olarak tartışılmıştır), iki bileşeninden biri olarak açıkça doğrusal dikkati (bir çekirdek yöntemi) kullanır.31

**Learnable Patterns (Öğrenilebilir Desenler)**

Birçok yeni modelin veriye bağlı ("öğrenilebilir") bileşenleri olsa da, hiçbiri Reformer (karma öğrenen) veya Sinkhorn (sıralama öğrenen) gibi modeller kadar saf bir şekilde bu kategoriye girmez. Eğilim, ya tamamen tekrarlamalı modellere ya da kapılamalı ayrıştırılmış desenlere kaymıştır. Hyena (kapılama) ve Mamba'daki (seçim) veri bağımlılığı, bu kavramın bir evrimi olarak görülebilir.

## Sonuç ve Geleceğe Bakış

2022 sonrası dönem, tek bir "Transformer katili" üretmek yerine, mimarilerin çeşitlenmesine yol açmıştır. Ana mücadele, dikkati iyileştirmek (FlashAttention) ile onu tamamen değiştirmek (SSM'ler, Hyena) arasında sürmektedir. Bu raporun bulguları, gelecekteki araştırma yönelimlerini şekillendirecek birkaç ana eğilimi ortaya koymaktadır:
Saflığın Sonu: Jamba ve Based gibi en güçlü yeni modeller hibrittir. Bu, geleceğin tek bir mimarinin kazanmasıyla değil, farklı bileşenleri (dikkat, tekrarlama, evrişim) en iyi yaptıkları işler için kullanan sofistike modeller yaratmakla ilgili olduğunu göstermektedir.
Donanım ve Sistemlerin Merkezi Rolü: Verimlilik artık tamamen algoritmik bir sorun değildir. Donanım ortak tasarımı (FlashAttention, Mamba) ve çıkarım yığını optimizasyonu (PagedAttention, vLLM), performanslı yapay zeka sistemlerinin tasarımında artık birinci sınıf unsurlardır.
Gelecek Yönelimler: Alan, muhtemelen hibrit modellerin daha fazla araştırılmasına, belirli veri modaliteleri (örneğin, genomik, zaman serisi) için daha özel mimarilere ve donanım yetenekleriyle sürekli derin entegrasyona tanık olacaktır. Transformer'ların mükemmel geri çağırma yeteneği ile SSM'lerin verimliliği arasındaki gerilim, yeniliğin birincil itici gücü olmaya devam edecektir.
## Kaynakça
* A Survey of Retentive Network - arXiv, accessed June 29, 2025, https://arxiv.org/html/2506.06708v1
* FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness - deepsense.ai, accessed June 29, 2025, https://deepsense.ai/wp-content/uploads/2023/04/2205.14135.pdf
* MONARCH MIXER: A Simple Sub-Quadratic GEMM ... - OpenReview, accessed June 29, 2025, https://openreview.net/pdf?id=cB0BImqSS9
* Designing Hardware-Aware Algorithms: FlashAttention | DigitalOcean, accessed June 29, 2025, https://www.digitalocean.com/community/tutorials/flashattention
* Mamba: Revolutionizing Sequence Modeling with Selective State Spaces - Medium, accessed June 29, 2025, https://medium.com/@joeajiteshvarun/mamba-revolutionizing-sequence-modeling-with-selective-state-spaces-8a691319b34b
* Mamba: Linear-Time Sequence Modeling with Selective State Spaces - arXiv, accessed June 29, 2025, https://arxiv.org/pdf/2312.00752
* [2503.18970] From S4 to Mamba: A Comprehensive Survey on Structured State Space Models - arXiv, accessed June 29, 2025, https://arxiv.org/abs/2503.18970
* FlashAttention: Fast and Memory-Efficient Exact ... - deepsense.ai, accessed June 29, 2025, https://arxiv.org/abs/2205.14135
* Jamba: A Hybrid Transformer-Mamba Language Model - arXiv, accessed June 29, 2025, https://arxiv.org/html/2403.19887v1
* An Empirical Study of Mamba-based Language Models - arXiv, accessed June 29, 2025, https://arxiv.org/html/2406.07887v1
* State Space Models: Reshaping AI's Future Beyond Transformers - Dragonscale Newsletter, accessed June 29, 2025, https://blog.dragonscale.ai/state-space-models/
* Understanding the Mamba Model - How selective SSMs… - Medium, accessed June 29, 2025, https://medium.com/@srujananjali888/understanding-the-mamba-model-17610b8a5fe9
* Hardware-aware Algorithms for Sequence Modeling - Tri Dao | Stanford MLSys #87, accessed June 29, 2025, https://www.youtube.com/watch?v=foG0ebzuw34
* New LLM architectures // hack LLMs | by noailabs - Medium, accessed June 29, 2025, https://noailabs.medium.com/mamba-linear-time-sequence-modeling-with-selective-state-spaces-non-transformer-93a8778188f7
* Mamba Explained - The Gradient, accessed June 29, 2025, https://thegradient.pub/mamba-explained/
* Selective State Space Models Outperform Transformers at Predicting RNA-Seq Read Coverage - PubMed, accessed June 29, 2025, https://pubmed.ncbi.nlm.nih.gov/40027744/?utm_source=Chrome&utm_medium=rss&utm_campaign=None&utm_content=1nASi37tjavVgwsXmk5YUf_GRBPtoGVcaaaxKnz2ejNfc5MMoY&fc=None&ff=20250304205934&v=2.18.0.post9+e462414
* [2504.06304] Leveraging State Space Models in Long Range Genomics - arXiv, accessed June 29, 2025, https://arxiv.org/abs/2504.06304
* Codestral Mamba - Mistral AI, accessed June 29, 2025, https://mistral.ai/news/codestral-mamba
* Retentive Network: A Successor to Transformer for Large Language ..., accessed June 29, 2025, https://openreview.net/forum?id=UU9Icwbhin
* Retentive Network - OpenReview, accessed June 29, 2025, https://openreview.net/pdf?id=sxZlp9ZoHD
* RMT: Retentive Networks Meet Vision Transformers - arXiv, accessed June 29, 2025, https://arxiv.org/html/2309.11523v1
* [R] Retentive Network: A Successor to Transformer for Large Language Models - Reddit, accessed June 29, 2025, https://www.reddit.com/r/MachineLearning/comments/152u5va/r_retentive_network_a_successor_to_transformer/
* RWKV: Reinventing RNNs for the Transformer Era, accessed June 29, 2025, https://arxiv.org/abs/2305.13048
* The Evolution of RWKV: Advancements in Efficient Language Modeling - arXiv, accessed June 29, 2025, https://arxiv.org/html/2411.02795v1
* RWKV Architecture History, accessed June 29, 2025, https://wiki.rwkv.com/advance/architecture.html
* Repeat After Me: Transformers are Better than State Space Models at Copying [R] - Reddit, accessed June 29, 2025, https://www.reddit.com/r/MachineLearning/comments/1aj9swv/repeat_after_me_transformers_are_better_than/
* Repeat After Me: Transformers are Better than State Space Models at Copying, accessed June 29, 2025, https://kempnerinstitute.harvard.edu/research/deeper-learning/repeat-after-me-transformers-are-better-than-state-space-models-at-copying/
* [D] What Are the Fundamental Drawbacks of Mamba Compared to Transformers? - Reddit, accessed June 29, 2025, https://www.reddit.com/r/MachineLearning/comments/1ayog60/d_what_are_the_fundamental_drawbacks_of_mamba/
* Mamba Simplified - Part 2 - S4 and Mamba - Prem AI Blog, accessed June 29, 2025, https://blog.premai.io/s4-and-mamba/
* Repeat After Me: Transformers are Better than State Space Models at Copying Transformers are Better than State Space Models at C - arXiv, accessed June 29, 2025, https://arxiv.org/pdf/2402.01032
* Based: Simple linear attention language models balance the recall-throughput tradeoff, accessed June 29, 2025, https://hazyresearch.stanford.edu/blog/2024-03-03-based
* Repeat After Me: Transformers are Better than State Space Models at Copying - GitHub, accessed June 29, 2025, https://raw.githubusercontent.com/mlresearch/v235/main/assets/jelassi24a/jelassi24a.pdf
* 03-02 Hardware-aware Algorithms for Efficient Machine Learning - cs.Princeton, accessed June 29, 2025, https://www.cs.princeton.edu/events/26343
* FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision - arXiv, accessed June 29, 2025, https://arxiv.org/html/2407.08608v1
* [SPCL_Bcast #50] Hardware-aware Algorithms for Language Modeling - YouTube, accessed June 29, 2025, https://www.youtube.com/watch?v=SyB-GVnCX9Q
* FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision - OpenReview, accessed June 29, 2025, https://openreview.net/pdf?id=tVConYid20
* Hyena - Hugging Face Community Computer Vision Course, accessed June 29, 2025, https://huggingface.co/learn/computer-vision-course/unit13/hyena
* arxiv.org, accessed June 29, 2025, https://arxiv.org/abs/2302.10866
* Hyena Hierarchy: Towards Larger Convolutional Language Models, accessed June 29, 2025, https://proceedings.mlr.press/v202/poli23a/poli23a.pdf
* MONARCH MIXER: A Simple Sub-Quadratic GEMM-Based Architecture, accessed June 29, 2025, https://par.nsf.gov/servlets/purl/10494106
* Monarch Mixer: Revisiting BERT, Without Attention or MLPs - Hazy Research, accessed June 29, 2025, https://hazyresearch.stanford.edu/blog/2023-07-25-m2-bert
* arxiv.org, accessed June 29, 2025, https://arxiv.org/abs/2310.12109
* [2403.19887] Jamba: A Hybrid Transformer-Mamba Language Model - arXiv, accessed June 29, 2025, https://arxiv.org/abs/2403.19887
* Overall comparison on GLUE and SuperGLUE. Switch Transformer-base-8 is... - ResearchGate, accessed June 29, 2025, https://www.researchgate.net/figure/Overall-comparison-on-GLUE-and-SuperGLUE-Switch-Transformer-base-8-is-used-as-the-PLM_tbl1_384218684
* Jamba: A Hybrid Transformer-Mamba Language Model - arXiv, accessed June 29, 2025, https://arxiv.org/pdf/2403.19887
* Deploying AI21's Jamba 1.5 Mini with NexaStack, accessed June 29, 2025, https://www.nexastack.ai/blog/deploying-ai21-jamba-1-5-mini
* AI21 Unveils Jamba-Instruct: A Powerful Instruction-Tuned Model for Enterprise Use, accessed June 29, 2025, https://www.maginative.com/article/ai21-unveils-jamba-instruct-a-powerful-instruction-tuned-model-for-enterprise-use/
* What is PagedAttention? - Hopsworks, accessed June 29, 2025, https://www.hopsworks.ai/dictionary/pagedattention
* PagedAttention - Hugging Face, accessed June 29, 2025, https://huggingface.co/docs/text-generation-inference/conceptual/paged_attention
* vLLM and PagedAttention: A Comprehensive Overview | by Abonia Sojasingarayar, accessed June 29, 2025, https://medium.com/@abonia/vllm-and-pagedattention-a-comprehensive-overview-20046d8d0c61
* PagedAttention and vLLM Explained: What Are They? - HackerNoon, accessed June 29, 2025, https://hackernoon.com/pagedattention-and-vllm-explained-what-are-they
* Paged Attention and vLLM | Continuum Labs, accessed June 29, 2025, https://training.continuumlabs.ai/inference/why-is-inference-important/paged-attention-and-vllm
* But what is Paged Attention !! - YouTube, accessed June 29, 2025, https://www.youtube.com/watch?v=Bqrz3-MWmkU
* [2506.06708] A Survey of Retentive Network - arXiv, accessed June 29, 2025, http://www.arxiv.org/abs/2506.06708