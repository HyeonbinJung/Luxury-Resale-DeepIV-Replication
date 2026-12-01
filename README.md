# Luxury Resale Deep IV Replication

리셀(재판매) 플랫폼에서 **가격 프리미엄이 거래 속도(inter-transaction time)에 미치는 인과 효과**를 Deep Instrumental Variables(Deep IV)로 추정한 기존 연구의 리플리케이션 패키지와, 같은 분석을 StockX 데이터로 확장하기 위해 수집·정제한 데이터를 함께 담은 저장소입니다.

```
.
├── JNM Dataverse/                 # 기존 연구 리플리케이션 패키지 (원본)
│   ├── README.rtf
│   ├── data/DeepIV model data v2.0.0.ftr   # 학습 데이터 (~760MB, Git LFS)
│   ├── python/train.py                     # Deep IV 학습 스크립트
│   ├── python/EC2 set-up.txt               # AWS EC2 환경 설정
│   ├── jupyter/Table 1 and Figure 2.ipynb  # 기술통계, 모델 없이 본 근거
│   ├── jupyter/Figure 5.ipynb              # 주요 결과 (반사실 예측 곡선)
│   └── model/                              # 학습된 모델 저장 위치 (비어 있음)
├── StockX_cleaned/                # StockX 스크래핑 데이터 정제본 (CSV 5개)
└── dataset_stockx-scraper_2026-12-01_02-23-15-342.xlsx   # StockX 스크래핑 원본
```

---

## 1. 기존 연구 방식

### 1.1 연구 질문과 데이터

- **질문:** 리셀 가격이 정가(MSRP)보다 얼마나 높은지(가격 프리미엄)가 그 상품이 다시 거래되기까지 걸리는 시간에 어떤 영향을 주는가?
- **데이터:** 한국 리셀 플랫폼 KREAM의 거래 데이터. 상품 **45,691개**, 거래 **16,242,602건**, 거래 연도 **2020–2024**.
  - 정가는 원화(KRW)로 기록되어 있으며, 노트북에서는 `/1300`으로 달러로 환산합니다.
  - 카테고리(거래 건수 기준): shoes 11.1M, top 2.3M, accessory 0.8M, outer 0.7M, bag 0.6M, bottom 0.4M, wallet 0.16M, clock 0.03M
  - 브랜드 98개 (Nike, Jordan, Adidas, New Balance, Stussy, Asics, Supreme 순으로 거래가 많음)

### 1.2 변수 구성 (`DeepIV model data v2.0.0.ftr`, 217개 컬럼)

| 역할 | 변수 | 설명 |
|---|---|---|
| 종속변수 Y | `itt_hour_ln` | 같은 상품의 직전 거래 이후 걸린 시간(시간 단위)의 로그 |
| 처치변수 T | `premium_perc` | 가격 프리미엄 = 거래가 / 정가 − 1 (중앙값 약 13.7%) |
| 도구변수 Z | `likes_count_cumsum_1k` | **가장 유사한 상품**의 누적 좋아요 수(천 단위) |
| 통제변수 X | `msrp_dollar_ln` | 정가(달러)의 로그 |
| | `with_release_date` | 발매일이 있는지 여부 (약 73%가 있음) |
| | `days_since_release_ln` | 발매 후 경과일의 로그 |
| | `category_1`, `brand_rename`, `yyyy`, `mm` | 카테고리, 브랜드, 연도, 월 더미 |
| | `VAE0` – `VAE199` | VAE(변분 오토인코더)로 추출한 200차원 상품 벡터 |
| 기타 | `product_id`, `txn_id`, `release_price`, `release_date`, `num_fashion_looks`, `inter_transaction_time`, `itt_hour` | 식별자, 원 단위 정가, 기술통계용 변수 |

### 1.3 식별 전략

가격 프리미엄은 수요가 높아서 생기기도 하므로, 프리미엄과 거래 속도를 그냥 회귀하면 내생성이 생깁니다. 기존 연구는 **유사 상품의 인기도**를 도구변수로 씁니다. 유사 상품의 인기는 대상 상품의 가격 기대(프리미엄)에 영향을 주지만, 대상 상품의 거래 속도에는 프리미엄을 통해서만 영향을 준다는 가정입니다. VAE 상품 벡터는 상품의 외형과 특성을 통제하는 고차원 공변량으로 들어갑니다.

### 1.4 추정: Deep IV (`python/train.py`)

`econml.iv.nnet.DeepIV`로 두 단계 신경망을 학습합니다.

1. **1단계 (treatment model):** (Z, X) → T의 조건부 분포. 10개 성분의 가우시안 혼합 밀도 네트워크(`n_components=10`)
2. **2단계 (response model):** (T, X) → Y. 1단계 분포에서 T를 샘플링해 학습

| 항목 | 설정 |
|---|---|
| 네트워크 | 두 모델 모두 Dense 128 → 64 → 32 (ReLU, BatchNorm, Dropout 0.2). 2단계 출력은 Dense 1 (ReLU) |
| 입력 차원 | X 326개 + 1 (Z 또는 T) |
| 최적화 | Adam, lr = 1e-7, clipvalue = 1.0 |
| 학습 | epochs 100, batch 128, validation split 0.2, EarlyStopping(patience=3) |
| 시드 | 1004 (GlorotUniform 초기화) |
| 결과물 | `model/DeepIV_effect_model.h5` |
| 소요 시간 | AWS EC2 `c6i.16xlarge`에서 약 22시간 |

### 1.5 결과 재현

| 산출물 | 파일 | 내용 |
|---|---|---|
| Table 1 | `jupyter/Table 1 and Figure 2.ipynb` | 상품 단위 기술통계(평균 거래 간격, 평균 프리미엄, 거래 수, 정가, 발매일 유무, 경과 개월(기준일 2024-07-05), 패션 룩 수)와 거래 단위 기술통계 |
| Figure 2 | 같은 노트북 | 프리미엄(%)과 log(거래 간격)의 3차 다항 회귀 산점도 (상위 1% 제외). 모델 없이 본 상관관계 |
| Figure 5 | `jupyter/Figure 5.ipynb` | 학습된 효과 모델로 반사실 log(거래 간격)를 예측하고, 프리미엄 1%p 구간별 평균을 LOWESS(frac=0.15)로 평활해 그린 곡선. 0%(정가) 지점에 기준선 |

### 1.6 실행 환경 (`python/EC2 set-up.txt`)

```bash
conda create -n deepiv python=3.9
conda activate deepiv
conda install tensorflow==2.6.0 keras
conda install -c conda-forge econml tqdm jupyterlab_execute_time
conda install jupyter notebook matplotlib numpy==1.23.4
pip install pyarrow
# GPU(g5.8xlarge)에서는 keras-gpu, pandas==1.2.5 사용
```

```bash
cd "JNM Dataverse/python"
python train.py      # ../data 에서 읽고 ../model 에 저장
```

> 데이터 파일은 Git LFS로 관리됩니다. 클론 후 `git lfs pull`로 받으세요.

---

## 2. StockX 데이터 (`StockX_cleaned/`)

StockX 상품 페이지를 스크래핑한 원본(`dataset_stockx-scraper_2026-12-01_02-23-15-342.xlsx`, 시트 1개, 상품당 1행의 넓은 형식)을 정규화한 테이블 5개입니다. 수집 시점은 2026-12-01입니다.

### 2.1 공통 규칙

- 모든 테이블은 `product_id` + `source_row`(원본 엑셀의 행 번호)로 조인합니다.
- `Products`, `Sales`의 가격은 달러 단위(원본 값 ÷ 100)입니다. **`Variants`, `Other_fields`는 원본 단위(센트)를 그대로 둡니다.**
- 시간은 UTC입니다.
- 중복 제거나 결측 보간은 하지 않았습니다.
- 관측된 거래 내역은 전체 거래 이력이 아닐 수 있습니다 (아래 2.4 참고).

### 2.2 테이블 개요

| 파일 | 행 수 | 단위 | 내용 |
|---|---:|---|---|
| `Products.csv` | 1,357 | 상품 | 상품 메타데이터, 정가, 현재 시세 |
| `Sales.csv` | 213,390 | 거래 | 개별 체결 내역 (시각, 사이즈, 가격) |
| `Variants.csv` | 13,375 | 상품 × 사이즈 | 사이즈별 호가와 재고 |
| `Images.csv` | 18,980 | 이미지 | 360° 이미지와 미디어 URL |
| `Other_fields.csv` | 38,294 | 상품 × 필드 | 나머지 원본 필드 (긴 형식) |

### 2.3 테이블별 컬럼

**`Products.csv`** (23개 컬럼)

| 컬럼 | 설명 | 결측 |
|---|---|---:|
| `product_id` | StockX 상품 UUID | 0 |
| `title`, `brand`, `model`, `colorway`, `style_id` | 상품명, 브랜드, 모델, 컬러웨이, 품번 | colorway 765, style_id 329 |
| `category_1` / `_2` / `_3` | 카테고리 3단계 | `_3` 712 |
| `product_category` | sneakers / streetwear / handbags / watches / collectibles | 0 |
| `gender` | men / unisex / women / kids | 0 |
| `release_date` | 발매일 (1983-02-01 ~ 2026-12-12) | 329 |
| `currency` | 모두 USD | 0 |
| `retail_price` | 정가(MSRP) | 135 |
| `current_price`, `lowest_ask`, `highest_bid`, `ask_count` | 수집 시점의 시세, 최저 판매 호가, 최고 구매 호가, 판매 호가 수 | lowest_ask 15, highest_bid 55 |
| `image_url`, `product_url`, `description` | 대표 이미지, 상품 페이지, 설명 | description 568 |
| `source_row` | 원본 엑셀 행 번호 | 0 |
| `observed_sales_count` | 이 상품에서 수집된 거래 수 | 0 |

**`Sales.csv`**: `product_id`, `source_row`, `sale_index`(최신순 0부터), `currency`(USD), `sold_at_utc`, `size`(예: `US M 10`, `US L`), `order_type`(STANDARD 140,339 / EXPRESS 73,051), `sale_price`

**`Variants.csv`**: 사이즈별 `extraInfo/askCount`, `extraInfo/highestBid`, `extraInfo/lowestAsk`, `extraInfo/size`, `price/current`, `price/stockCount`, `price/stockStatus`(InStock 9,455 / OutOfStock 3,920), 사이즈 라벨(`title`), 변형 ID(`id`)

**`Images.csv`**: `image_group`(`extraInfo/images360` 16,840장 / `medias` 2,140장), `image_index`, `url`, `alt`·`type`·`media_index`(`medias`에만 있음)

**`Other_fields.csv`**: `original_field` / `value` 형식. 주요 필드는 breadcrumbs(카테고리 경로), `extraInfo/sizeCharts`, `details/full_desc`·`short_desc`, `tags`, `extraInfo/condition`, `extraInfo/listingType`, `extraInfo/country`, `extraInfo/market/lowestAskSize`·`highestBidSize`, `source/crawlUrl` 등

### 2.4 구성과 주의사항

**상품 구성**
- 상품 1,357행, 고유 ID 1,356개. `38d9d6d4-…`(Louis Vuitton Slender Wallet Monogram Eclipse)가 `source_row` 172와 828에 두 번 나옵니다.
- `category_1`: Accessories 431, Sneakers 406, Apparel 306, Shoes 195, Collectibles 13, Trading Cards 6
- 브랜드 62개. 상위는 Nike 120, Supreme 87, adidas 83, Gucci 79, Hermes 79, Dior 78, Cartier 76, Louis Vuitton 75, Prada 67, Chanel 62, Jordan 61, Balenciaga 56입니다. 기존 연구(KREAM)보다 **명품 브랜드 비중이 높습니다.**
- 정가 중앙값 $260 (최대 $28,500), 현재가 중앙값 $265

**거래 내역**
- 거래가 있는 상품 1,256개. 100개 상품은 수집된 거래가 0건입니다.
- 거래 시각은 2012-07 ~ 2026-12-01이지만 **66%(140,850건)가 2026년**에 몰려 있습니다. 최근 거래 위주로 수집되었기 때문입니다.
- **상품당 최대 288건까지만 수집되었습니다.** 568개 상품이 정확히 288건이므로, 이 상품들은 과거 거래가 잘려 있습니다.
- 288건을 채운 상품의 마지막 행(`sale_index = 287`)은 `sold_at_utc`와 `size`가 비어 있습니다 (570행). 거래 간격을 계산할 때는 이 행을 빼야 합니다.
- 거래가 중앙값 $170, 정가 대비 프리미엄 중앙값 약 +1% (정가가 있는 205,618건 기준)

### 2.5 기존 연구 변수와의 대응

| 기존 연구 변수 | StockX에서 만드는 방법 | 가능 여부 |
|---|---|---|
| `itt_hour_ln` | `Sales`를 상품별로 `sold_at_utc` 정렬 후 차분 | 가능 (288건 상한 때문에 기간이 짧음) |
| `premium_perc` | `sale_price / retail_price − 1` | 가능 (정가 결측 135개 상품 제외) |
| `msrp_dollar_ln` | `log(retail_price)` | 가능 |
| `with_release_date`, `days_since_release_ln` | `release_date` | 가능 |
| `category_1`, `brand_rename`, `yyyy`, `mm` | `Products`, `sold_at_utc` | 가능 (카테고리 체계가 다르므로 매핑 필요) |
| `VAE*` | `Images.csv`의 360° 이미지로 VAE 학습 | 새로 만들어야 함 |
| `likes_count_cumsum_1k` (도구변수) | StockX에는 좋아요 수가 없음 | **대체 도구변수 필요** |
| `num_fashion_looks` | 없음 | 불가 |

추가로 StockX에는 사이즈(`size`), 주문 유형(`order_type`), 사이즈별 호가(`Variants`)가 있어서, 기존 연구에 없던 사이즈 단위 분석도 할 수 있습니다.

---

## 3. 참고

- 기존 연구 리플리케이션 패키지의 원래 설명은 [JNM Dataverse/README.rtf](JNM%20Dataverse/README.rtf)에 있습니다.
- StockX 정제 규칙의 원래 메모는 [StockX_cleaned/README.txt](StockX_cleaned/README.txt)에 있습니다.
