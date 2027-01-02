# M19 · OpenCourant 원본 입력 조사

## 대상과 판정

OpenCourant `b86362f3e70a24fd6bc0d7b0cfdfaf8dd810d592`의 `qa-tests/miniqa`에서
모든 `*_0000.rad`를 [공개 리더](../miniexp/io/rad/__init__.py)로 읽었다.
단일 부품의 이동벽 충돌과 솔리드·셸 조립체의 자기 접촉을 대표로 선정했다.
원본 카드·계수·QA 기준을 그대로 두고 첫 거부를 기록한다. 미지원 입력의 명시적
거부는 RECORD이고, 원본 완주와 물리 검증은 미달이다. 카드 무시 또는 지원 범위
안의 오답은 BLOCK이다. 이 조사는 코어나 리더의 허용 범위를 변경하지 않는다.

| mini-explicit 단계 | 원본 결과 |
|---|---|
| 입력 해석 | Starter 81개 모두 거부. 별도 Engine이 있는 80개 모두 Engine 해석 전 중단. 단일 파일 1개는 Starter 안의 `/RUN`에서 거부 |
| 모델 생성 | 검증된 모델 반환 0개. 모든 첫 오류가 Starter 카드 처리 중 발생하여 전체 참조 해석·검증에 도달하지 못함 |
| 시간 적분 | 시작 0개, 완주 0개. CPU·CUDA와 두 정밀도 공통으로 장치 선택 전 중단 |
| 물리 판정 | 81개 모두 미검증. 반력·변형·흡수 에너지·보존량·종료 시각의 동일 덱 오차 및 적분 시간·메모리 비교 불가 |

첫 거부 분포는 [M12 조사](m12_diagnostics.md)와 같았다.
`/RANDOM` 25개, `/ANALY` 23개, `/MEMORY` 8개, `/SPMD` 6개,
`/BEGIN` 행 수·헤더 7개, ALE 4개, `/MAT/PLAS_JOHNS` 추가 행 3개,
`/DEF_SHELL`·`/MOVE_FUNCT`·`/MAT/LAW66`·`/RUN`·`/IOFLAG` 각 1개다.
`mapSimple`의 Iplas 기본값 차이 경고 후 실제 중단은 `/MOVE_FUNCT/1`이다.

## 대표 원본 대조

두 덱 모두 kg–mm–ms 단위다. 아래 첫 거부 이후의 항목은 원본 카드와
리더의 지원 조건을 대조한 결과다. 앞선 카드를 삭제하고 재시도하지 않았다.

**부품** · `SOLIDES/TYPE6_LAW28/data/LAW28_0000.rad`는 한 변 100 mm인 HEX8
한 개의 바닥 절점 1–4를 z 방향으로 고정한다. 33행 `/RANDOM`에서 거부된다
(잡음 0.001, 시드 0). 다음 조건도 충족하지 않는다.

- 61행 LAW28은 E=6.4289999, G=2.49999999이고 두 Iflag가 0이다.
  [M17](m17.md)의 G=E/2 및 Iflag=1 조건과 다르다. 114행 TYPE6은
  Isolid=0, Ismstr=0, φ=90°이고 현재 리더는 1, 2, 0°를 요구한다.
- 137행 벽은 절점 9에서 질량 200000, 초기 z 속도 −5, 탐색 거리 30으로
  움직인다. 현재 고정벽·명시적 절점군으로 대체하면 반동과 초기 접촉 조건이 달라진다.
- `/TH/RWALL` 등 출력 요청도 지원하지 않는다. Engine의 종료 시각은 50 ms,
  CFL은 0.5다. 동봉 `ref.extract`의 600사이클 시각 45.91 ms는 종료 시각보다 이르다.

**조립체** · `INTERF/INT_25/hexa8/data/model_00_0000.rad`는 절점 409개,
알루미늄 HEX8 120개(부품 1–3 각 40개), 강재 셸 180개(부품 5)로 구성된다.
27행 `/MAT/PLAS_JOHNS/1`의 38행 열 매개변수 네 값이 모두 0이지만
[LAW2 리더](../miniexp/io/rad/materials.py)가 허용하는 다섯 행을 넘는다.

- 825행 솔리드의 Isolid=14, Ismstr=−1은 지원하지 않는다. 853행 TYPE25는
  마찰 0.2, Iedge=1000이다. [접촉 리더](../miniexp/io/rad/symmetric_contact.py)는
  이 Iedge를 허용하지만 Idel=1, Igap0=1, Inacti=5를 허용하지 않는다.
  [접촉면 검증](../miniexp/model/contact.py)은 TYPE25에 부품 1·2·3·5를 묶는
  `/SURF/PART/ALL`과 한 면 집합 안의 솔리드·셸 혼합을 모두 거부한다.
- 부품 5를 고정하고 강체 기준 절점 170의 X 이외 자유도를 구속한다.
  X 방향 강제 변위 함수 (0,0)→(1,1)의 시간·변위
  배율은 10과 −25다. `/TH/RBODY`, `/TH/INTER` 및 끝에 슬래시가 붙은
  Engine 헤더 `/RUN/model_00/1/`도 지원하지 않는다. 종료 시각은 5 ms다.
  동봉 `ref.extract`의 8000사이클 시각 4.753 ms와 ERROR −25.4는
  이번 실행의 종료점이나 새 허용차로 쓰지 않았다.

원전은 OpenCourant `starter/source/` 아래
`materials/mat/mat028/hm_read_mat28.F` 110–145행(독립 탄성계수와 함수),
`materials/mat/mat002/hm_read_mat02_jc.F90` 134–137행(열 항),
`interfaces/int25/hm_read_inter_type25.F` 225–239, 544–545, 600–613행(접촉 플래그)이다.

## 재현

저장소 루트에서 외부 원본의 `miniqa` 디렉터리를 지정한다.

```powershell
.venv\Scripts\python.exe -m examples.m19_inventory ..\OpenCourant\qa-tests\miniqa
.venv\Scripts\python.exe -m pytest -q tests/test_m19_inventory.py -m host
```

[조사 도구](../examples/m19_inventory.py)는 상대 경로, Starter와 동명 첫 Engine의
파일 바이트 SHA-256, 첫 예외와 모델 반환 여부를 JSON으로 출력한다.
Engine 해시가 있어도 해당 파일의 해석을 보장하지 않는다. 후속 재시작 파일은
조사 대상에서 제외했다. 별도 Engine이 없는 경우에도 Starter 모델 반환과
시간 적분을 구분한다. 원본과 개별 실행 기록은 외부에 배포하지 않는다.
