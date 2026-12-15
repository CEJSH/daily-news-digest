from __future__ import annotations

import re

HARD_EXCLUDE_KEYWORDS = [  # 보고서/행사/홍보성 등 즉시 제외 키워드
    # "보고서"/"신청"/"접수"는 단독으로 쓰면 "분기 보고서 제출", "파산 신청", "신고 접수" 같은
    # 정상 기사까지 걸려서, 행사·발간 공지에 쓰이는 표현으로 좁혔다.
    # "브리프"는 "[차이나 브리프]"처럼 언론사 정규 코너명으로도 쓰여 제외했다.
    "동향", "동향리포트", "리포트", "백서", "자료집", "연구보고서", "보고서 발간", "보고서를 발간",
    "세미나", "웨비나", "컨퍼런스", "포럼", "행사", "모집",
    "참가 신청", "참여 신청", "신청 접수", "신청하세요", "접수 중", "접수 마감", "접수 시작",
    "홍보", "프로모션", "할인", "출시기념", "기자수첩",
    # 영문은 단어 경계로 매칭한다 (processing/keyword_match.py). "reports"/"reported"는 걸리지 않는다.
    "whitepaper", "report", "brief", "webinar", "conference", "forum",
    "promotion", "apply now"
]

# 제외 키워드 검사 전에 지우는 정상 표현. 키워드와 겹치지만 뉴스에서 흔히 쓰이는 말.
KEYWORD_ALLOW_PHRASES = [
    # HARD_EXCLUDE_KEYWORDS
    "jobs report", "earnings report", "news report", "media report", "press report",
    "report shows", "report says", "report finds", "report found", "report suggests",
    "press conference", "news conference", "world economic forum",
    "할인율", "행사하", "행사할", "행사해", "행사한", "권 행사", "권을 행사", "력 행사", "력을 행사",
    "자금 모집",
    # EXCLUDE_KEYWORDS ("스타"는 연예 키워드, "actor"는 배우)
    "threat actor", "nexus actor", "state actor", "malicious actor",
    "스타트업", "스타링크", "스타십", "스타벅스", "스타게이트",
    # LOCAL_PROMO_KEYWORDS
    "카페24",
]

HARD_EXCLUDE_URL_HINTS = [  # URL에 포함되면 제외하는 힌트 경로
    "/report", "/whitepaper", "/webinar", "/seminar", "/conference", "/event", "/download"
]

EXCLUDE_KEYWORDS = [  # 연예/스포츠/사건사고/감성성 기사 제외 키워드
    "연예", "스타", "걸그룹", "보이그룹", "아이돌", "배우", "가수", "예능", "드라마", "영화",
    "팬미팅", "컴백", "앨범", "뮤직비디오", "뮤비", "티저", "화보", "열애", "결별", "이혼",
    "결혼", "출산", "야구", "축구", "농구", "배구", "골프", "e스포츠", "K리그", "KBO",
    "프리미어리그", "챔피언스리그", "살해", "살인", "폭행", "성폭행", "강간", "납치", "사망",
    "시신", "징역", "맛집", "카페", "뷰맛집", "여행기", "관광지", "연휴", "날씨",
    "미세먼지", "교통통제", "경악", "발칵", "알고보니", "이유는", "근황", "포착", "망신",
    "누리꾼", "갑론을박", "결국", "정체", "충격", "헉", "소름", "이게 얼마", "대참사",
    "대박", "주의보", "레전드", "웃음", "웃겼", "눈물", "entertainment", "celebrity",
    "girl group", "boy group", "idol", "actor", "singer", "variety show", "drama", "movie",
    "fan meeting", "comeback", "album", "music video", "teaser", "photoshoot", "dating",
    "breakup", "divorce", "marriage", "childbirth", "baseball", "soccer", "basketball",
    "volleyball", "golf", "esports", "K League", "KBO", "Premier League",
    "Champions League", "murder", "killing", "assault", "sexual assault", "rape", "kidnapping",
    "death", "corpse", "police", "arrest", "detention", "trial", "prison sentence", "lawsuit",
    "restaurant", "cafe", "tour spot", "travel diary", "tourism", "holiday", "weather",
    "fine dust", "traffic control", "shock", "scandal", "caught on camera", "backlash",
    "controversy", "reason why", "latest update", "netizens", "argument", "eventually",
    "identity", "disaster", "huge", "warning", "legendary", "funny", "laughter", "tearful",
    "읍사무소", "면사무소", "마을회관", "체험 행사", "지역 소식", "전통시장", "지역주민",
    "마을 주민", "농촌 체험", "어촌 체험", "지역 축제", "군민", "공모 사업"
]

POLITICAL_ACTOR_KEYWORDS = [
    "국민의힘", "더불어민주당", "민주당", "여당", "야당", "의원", "대표", "원내대표",
    "대통령", "장관", "청와대", "국회", "정당",
]

POLITICAL_COMMENTARY_KEYWORDS = [
    "비판", "주장", "촉구", "지적", "발언", "주문", "강조", "남 탓", "책임",
    "공방", "논쟁", "압박", "경고",
]

POLICY_ACTION_KEYWORDS = [
    "법안", "개정", "시행령", "규정", "규제", "가이드라인", "인허가", "과징금",
    "의결", "통과", "발효", "시행", "유예", "합의", "처리",
]

SOURCE_TIER_A = {  # 신뢰도 상위 A 등급 소스(우선 선별)
    "Reuters", "Bloomberg", "Financial Times", "The Wall Street Journal", "WSJ","J.P. Morgan","Goldman Sachs (Global Research)","Gartner",
    "연합뉴스", "한국경제", "매일경제", "서울경제","The Economist","CNBC","AP", "AFP","The New York Times","NYT","Ars Technica"
}

SOURCE_TIER_B = {  # 신뢰도 B 등급 소스(보조 선별)
    "중앙일보", "동아일보","MBC","SBS","KBS","YTN","조선일보", "한겨레", "경향신문", "머니투데이","Wired","이데일리","블로터","비즈워치",
    "전자신문", "ZDNet Korea", "TechCrunch", "The Verge","MIT Technology Review","Semafor","디일렉",
    # 종합 브리핑(사회·헬스·환경)용 전국 단위 통신사·종합일간지
    "뉴시스", "뉴스1", "한국일보", "국민일보", "세계일보", "서울신문", "문화일보", "JTBC",
}

LOCAL_PROMO_KEYWORDS = [  # 지역 홍보·장터성 콘텐츠 제외 키워드
    "지역 특산품", "특산품", "홈쇼핑", "완판", "매진", "품절",
    "지역 축제", "지역 행사", "마을 축제", "농촌 체험", "어촌 체험", "체험 행사",
    # 단독 "주민"은 "원주민", "주민 반발", "주민소송" 같은 산업 기사까지 걸려 제외했다.
    "지역 소식", "지역 주민", "마을 주민", "읍사무소", "면사무소", "마을회관",
    "전통시장", "지역 상권", "지역경제 활성화", "관광객", "관광지", "맛집", "카페",
    # 지자체·기관 홍보성 (사회 피드에서 다수 유입)
    "표창", "장관상", "우수기관", "우수사례", "최우수", "봉사", "나눔", "김장", "기탁",
    "지원금 전달", "후원금 전달", "준공식", "개소식", "경진대회",
    "군수", "구청장", "도의회", "시의회", "군의회", "구의회",
    "local festival", "local community", "town festival", "county fair", "home shopping",
    "sold out", "local residents", "community event"
]

# 사회·헬스·환경 피드는 지자체 홍보성 소식이 대부분이라, 지자체가 주어인 기사를 거른다.
# (전국 단위 키워드 허용 목록은 "선원 최저임금 인상", "정년연장 입법" 같은 전국 기사까지 막아 쓰지 않는다.)
LOCAL_SCOPE_CHECK_CATEGORIES = {"사회", "헬스", "환경", "라이프"}
# "부천시, …", "인천 제물포구, …", "충남도, …", "서천군 기산면" 형태.
# 끝 글자만 보면 "제도,", "연구,", "공시," 같은 일반 단어도 걸리므로 LOCAL_GOV_COMMON_WORDS 로 제외한다.
LOCAL_GOV_NAME_RE = re.compile(r"([가-힣]{1,8})(특별시|광역시|특례시|시|군|구),")
LOCAL_GOV_PROVINCE_RE = re.compile(
    r"(?:경기|강원|충북|충남|전북|전남|경북|경남|제주|충청북|충청남|전라북|전라남|경상북|경상남)(?:특별자치)?도[,\s]"
)
LOCAL_GOV_SUBDISTRICT_RE = re.compile(r"[가-힣]{1,6}(?:시|군|구) [가-힣0-9]{1,6}(?:동|면|읍)(?:[,\s의은는이가]|$)")
LOCAL_GOV_COMMON_WORDS = {
    "연구", "요구", "추구", "기구", "지구", "도구", "가구", "입구", "출구", "영구", "친구", "강구", "구구",
    "공시", "개시", "고시", "게시", "지시", "전시", "즉시", "동시", "표시", "제시", "감시", "무시", "실시",
    "당시", "수시", "임시", "상시", "역시", "다시", "도시", "명시", "중시", "경시", "간주시",
    "장군", "아군", "적군", "공군", "해군", "육군", "미군", "국군", "대군", "직군", "약군",
}
# 사회·헬스·환경 기사 중 전국 단위 주체·범위가 드러난 기사에 가산점 (경제 신호만으로는 순위가 매겨지지 않음)
NATIONAL_SCOPE_KEYWORDS = [
    "정부", "국회", "대통령", "총리", "장관", "전국", "국민", "국가", "입법", "법안", "개정안", "시행",
    "고용노동부", "고용부", "노동부", "보건복지부", "복지부", "교육부", "환경부", "기후에너지환경부",
    "국토교통부", "국토부", "기획재정부", "기재부", "행정안전부", "행안부", "여성가족부", "해양수산부",
    "질병관리청", "질병청", "통계청", "식약처", "공정위", "법무부", "경찰청",
    "최저임금", "국민연금", "건강보험", "대법원", "헌법재판소", "헌재",
    "민주노총", "한국노총", "경총", "의협", "의사협회", "전공의", "전교조", "oecd",
]
NATIONAL_SCOPE_BONUS = 1.5

LOCAL_GOV_TOKENS = [
    "시청", "군청", "구청", "시의원", "구의원", "군의원", "도의원", "교육지원청",
    "행정복지센터", "주민센터", "지역사회보장협의체",
]

DEDUPE_EVENT_TOKENS = {  # 이벤트 유형(투자·M&A·실적 등) 중복 판단 토큰
    "funding", "financing", "investment", "invests", "invest", "round", "series", "raise", "raised",
    "valuation", "capital", "funds",
    "acquisition", "acquire", "acquires", "merger", "m&a", "deal", "buyout", "stake", "takeover",
    "ipo", "listing", "listed", "offering",
    "earnings", "results", "guidance", "revenue", "profit", "loss",
    "sanction", "sanctions", "export", "control",
    "policy", "regulation", "bill", "law", "guideline", "rule",
    "enforcement", "investigation", "probe", "indictment", "prosecution", "lawsuit",
    "capex", "expansion", "build",
    "trade", "tariff", "tariffs", "negotiation", "negotiations", "talk", "talks", "summit", "meeting", "dialogue", "agreement",
    "투자", "투자유치", "자금조달", "펀딩", "라운드", "시리즈", "자금",
    "인수", "합병", "인수합병", "매각", "지분",
    "상장", "공모", "실적", "가이던스", "매출", "영업이익", "순이익", "실적발표",
    "제재", "관세", "수출통제", "규제", "법안", "정책", "가이드라인", "시행령",
    "고발", "기소", "수사", "조사", "검찰", "위반", "법위반", "담합", "반독점", "불공정",
    "증설", "설비", "투자계획",
    "무역", "협상", "회담", "정상회담", "협의", "대화", "합의", "협정",
}

DEDUPE_EVENT_GROUPS = {  # 이벤트 토큰을 카테고리로 묶어 중복 군집화
    "funding": {
        "funding", "financing", "investment", "invests", "invest", "raise", "raised",
        "round", "series", "valuation", "capital", "funds",
        "투자", "투자유치", "자금조달", "펀딩", "라운드", "시리즈", "자금",
    },
    "mna": {
        "acquisition", "acquire", "acquires", "merger", "m&a", "deal", "buyout", "stake", "takeover",
        "인수", "합병", "인수합병", "매각", "지분",
    },
    "ipo": {
        "ipo", "listing", "listed", "offering", "상장", "공모",
    },
    "earnings": {
        "earnings", "results", "guidance", "revenue", "profit", "loss",
        "실적", "가이던스", "매출", "영업이익", "순이익", "실적발표",
    },
    "sanctions": {
        "sanction", "sanctions", "export", "control", "제재", "수출통제",
    },
    "policy": {
        "policy", "regulation", "bill", "law", "guideline", "rule", "규제", "법안", "정책", "가이드라인", "시행령",
    },
    "enforcement": {
        "enforcement", "investigation", "probe", "indictment", "prosecution", "lawsuit",
        "고발", "기소", "수사", "조사", "검찰", "위반", "법위반", "담합", "반독점", "불공정",
    },
    "capex": {
        "capex", "expansion", "build", "증설", "설비", "투자계획",
    },
    "trade_talks": {
        "trade", "tariff", "tariffs", "negotiation", "negotiations", "talk", "talks", "summit", "meeting", "dialogue",
        "agreement", "무역", "관세", "협상", "회담", "정상회담", "협의", "대화", "합의", "협정",
    },
}

# dedupeKey에서 제거할 동사적/행위 표현 토큰
DEDUPE_ACTION_TOKENS = {
    "발표", "공시", "공개", "개최", "논의", "검토", "추진", "협의", "회의", "회담",
    "방문", "면담", "언급", "발언", "제안", "요구", "요청", "지시", "결정", "확정",
    "승인", "발효", "공포", "서명", "체결", "합의", "착수", "개시", "재개", "중단",
    "취소", "철회", "연기", "보류", "보고", "입장", "해명", "정정", "반박", "사과",
    "경고", "수사", "조사", "기소", "고발", "제재", "해제",
    "강조", "시사", "밝힘", "전망", "예상", "우려", "촉구", "지적", "비판",
    "주장", "평가", "진단", "분석", "해석", "설명", "입장문", "성명", "논평",
    "출시", "런칭", "런치", "출범",
    "announce", "announced", "announce", "disclose", "disclosed", "reveal", "revealed",
    "hold", "held", "discuss", "discussed", "review", "reviewed", "push", "pushed",
    "agree", "agreed", "sign", "signed", "approve", "approved", "decide", "decided",
    "launch", "launched", "release", "released", "unveil", "unveiled",
}

# 사건 구조(액션) 판정을 위한 동사/행위 토큰
DEDUPE_ACTION_RELATIONS = {
    "상승": {
        "상승", "상승세", "급상승", "급등", "강세", "반등", "상향",
        "rise", "rises", "rising", "surge", "rallies", "rally", "gain", "gains",
        "jump", "jumps", "soar", "soars", "increase", "increases", "up",
    },
    "하락": {
        "하락", "하락세", "급락", "약세", "하향", "하방",
        "drop", "drops", "fall", "falls", "decline", "declines", "plunge", "plunges",
        "slump", "slumps", "decrease", "decreases", "down", "dip", "dips",
    },
    "출시": {
        "출시", "공개", "선보", "발표", "런칭", "런치", "출범",
        "launch", "launches", "launched", "release", "releases", "released",
        "unveil", "unveils", "unveiled", "introduce", "introduces", "introduced",
        "rollout", "rolls", "rolled",
    },
}

# dedupe용 이슈 클러스터 상위 키(표준 라벨)
DEDUPE_CLUSTER_EVENT_LABELS = {
    "funding": "투자",
    "mna": "인수합병",
    "ipo": "상장",
    "earnings": "실적",
    "sanctions": "제재",
    "policy": "정책",
    "enforcement": "법집행",
    "capex": "설비투자",
    "trade_talks": "관세",
}

# 클러스터 도메인 키워드(상위 주제)
DEDUPE_CLUSTER_DOMAINS = {
    "에너지": {
        "에너지", "전력", "전기", "전력망", "천연가스", "natural gas", "lng", "원전", "원자력", "smr", "원자로",
        "energy", "power", "electricity", "nuclear",  "grid", "utility"
    },
    "반도체": {
        "반도체", "hbm", "메모리", "파운드리", "팹", "노광", "asml", "tsmc","euv", "수율", "계측", "미세공정", "나노", "2nm", "3nm", "gaa", "메트롤로지",   "패키징", "첨단패키징", "hpc", "칩", "fabless", "eda"
    },
    "ai": {
        "ai", "인공지능", "llm", "모델", "생성ai", "생성형", "gpu",  "npu", "accelerator", "추론", "학습", "training", "inference", "파라미터", "프롬프트"
    },
    "배터리": {
        "배터리", "전기차", "ev", "2차전지", "리튬", "양극재", "음극재","셀", "팩", "원통형", "파우치", "lfp", "ncm", "전해질", "분리막", "실리콘음극", "리사이클", "recycling"
    },
    "로봇": {
        "로봇", "robot","휴머노이드", "자율주행로봇", "로보틱스", "humanoid", "robotics"
    },
    "통신": {
        "통신", "5g", "6g",  "네트워크",
    },
    "클라우드": {
        "클라우드", "cloud", "데이터센터", "datacenter", "datacentre", "aws", "azure", "gcp", "hyperscaler","colocation", "코로케이션", "서버팜",
    },
    "금융": {
        "금융", "은행", "증권", "보험", "자산운용", "대출", "채권", "주식", "capital market", "bank",
    },
    "고용": {
        "고용", "실업", "일자리", "노동", "임금", "취업", "채용", "layoff", "employment", "job", "wage",
    },
    "헬스케어": {
        "헬스케어", "의료", "병원", "제약", "바이오", "보건", "의약", "백신", "healthcare", "pharma", "biotech",
    },
    "공급망": {
        "공급망", "물류", "조달", "납품", "재고", "supply chain", "logistics", "procurement",
    },
    "플랫폼규제": {
        "플랫폼", "앱마켓", "앱스토어", "독점", "반독점", "규제", "공정위", "공정거래위원회",
        "platform", "app store", "antitrust",
    },
}

# 주요 국가/지역 관계 상위 키
DEDUPE_CLUSTER_RELATIONS = {
    "한미": {"한국", "미국"},
    "미중": {"미국", "중국"},
    "한중": {"한국", "중국"},
    "한일": {"한국", "일본"},
    "미일": {"미국", "일본"},
    "미대만": {"미국", "대만"},
    "중대만": {"중국", "대만"},
    "한EU": {"한국", "유럽", "europe", "eu"},
    "미EU": {"미국", "유럽", "europe", "eu"},
    "중EU": {"중국", "유럽", "europe", "eu"},
    "미러": {"미국", "러시아", "러"},
    "중러": {"중국", "러시아", "러"},
    "미인도": {"미국", "인도"},
    "일중": {"일본", "중국"},
    "한북": {"한국", "북한"},
    "이스라엘이란": {"이스라엘", "이란"},
    "미중동": {"미국", "중동"},
}

DEDUPE_CLUSTER_MAX_TOKENS = 4
DEDUPE_CLUSTER_MAX_ENTITIES = 2

STOPWORDS = {  # 제목/요약 토큰 정규화 시 제거되는 불용어
    "the", "a", "an", "to", "for", "of", "and", "or", "in", "on", "with",
    "is", "are", "must", "should", "how", "become", "show", "little",
    # 한국어 기능어/완곡 표현
    "것", "수", "등", "등의", "등을", "등은", "및", "관련", "대한", "대해", "위해",
    "통해", "이번", "지난", "최근", "현재", "향후", "또", "이미", "계속", "추가",
    "가능", "가능성", "예상", "전망", "우려", "논의", "검토", "계획", "예정",
}

SANCTIONS_KEYWORDS = {
    "sanction", "sanctions", "export control", "entity list", "embargo", "asset freeze", "assets frozen",
    "shadow fleet",
    "수출통제", "블랙리스트", "자산 동결", "자산동결", "동결", "거래 금지", "거래금지", "금수", "금수조치", "embargo",
}

TRADE_TARIFF_KEYWORDS = {
    "tariff", "tariffs", "trade", "trade war", "trade talks", "negotiation", "agreement",
    "관세", "무역", "무역전쟁", "협상", "협정",
}

ALLOWED_IMPACT_SIGNALS = {
    "policy",
    "sanctions",
    "capex",
    "infra",
    "security",
    "earnings",
    "market-demand",
}

IMPACT_SIGNALS_MAP = {  # 영향도 신호어(카테고리별) 매핑 - 허용 라벨만 유지
    "policy": [
        "bill", "law", "amendment", "regulation", "rule", "policy", "guideline", "government",
        "parliament", "congress", "penalty", "fine", "license", "approval", "supervision",
        "tariff", "tariffs", "trade", "trade talks", "negotiation", "agreement",
        "법안", "개정", "시행령", "규정", "규제", "국회", "정부", "금융위", "공정위",
        "과징금", "인허가", "감독", "가이드라인", "관세", "무역", "협상", "협정",
        # 사회 분야 제도·결정 (노동·복지·의료·교육·기후)
        "최저임금", "총파업", "파업", "임단협", "단체협약", "임금협상", "특별감독", "근로감독",
        "연금개혁", "보험료율", "기본계획", "종합대책", "예산안", "의료수가", "의대 정원",
        "입시 제도", "감축 목표", "배출권",
    ],
    "sanctions": [
        "sanction", "sanctions", "export control", "entity list", "embargo", "asset freeze",
        "assets frozen", "shadow fleet",
        "수출통제", "블랙리스트", "자산 동결", "자산동결", "동결", "거래 금지", "거래금지", "금수", "금수조치", "embargo",
    ],
    "capex": [
        "capex", "expansion", "build", "construction", "plant", "factory", "line",
        "data center", "datacentre", "facility", "capacity", "utilization",
        "증설", "설비", "시설", "공장", "데이터센터", "건설", "라인", "캐팩스", "가동률", "가동",
    ],
    "infra": ["outage", "downtime", "disruption", "장애", "정전", "서비스 중단"],
    "security": [
        "breach", "hack", "leak", "attack", "ransomware", "cve", "vulnerability",
        "terror", "shooting", "public safety", "civil rights", "national security",
        "침해", "해킹", "유출", "공격", "랜섬웨어", "취약점", "민권", "총격", "테러", "안보",
        "격추", "위협", "드론", "유조선", "해협 봉쇄", "해협봉쇄",
    ],
    "earnings": [
        "earnings", "guidance", "consensus", "profit", "loss", "margin", "forecast", "outlook",
        "revenue", "disclosure", "quarter", "q1", "q2", "q3", "q4", "upgrade", "downgrade",
        "매출", "영업이익", "순이익", "실적", "컨센서스", "가이던스", "전망", "마진", "상향", "하향",
    ],
    "market-demand": [
        "sales", "demand", "deliveries", "shipments", "orders", "bookings", "inventory",
        "price increase", "price decrease", "pricing", "consumption", "consumer sentiment",
        "판매", "수요", "출하", "주문", "예약", "재고", "가격 상승", "가격 하락", "소비 둔화", "유가",
    ],
}

IMPACT_SIGNAL_BASE_LEVELS = {
    "policy": "med",
    "sanctions": "med",
    "capex": "med",
    "infra": "med",
    "security": "med",
    "earnings": "low",
    "market-demand": "low",
}

IMPACT_SIGNAL_LONG_TRIGGERS = {
    "policy": [
        "law passed", "enacted", "implemented", "effective date", "takes effect", "took effect",
        "budget approved", "appropriation approved", "treaty signed", "legally binding",
        "법안 통과", "법률 통과", "법률 시행", "발효", "효력 발생", "공포", "승인", "확정",
        "예산 승인", "예산 확정", "예산안 통과", "조약 서명", "협정 서명", "법적 구속력",
    ],
    "sanctions": [
        "sanctions imposed", "sanctions expanded", "secondary sanctions", "asset freeze",
        "assets frozen", "export ban", "export controls imposed", "designated", "blacklist",
        "제재 부과", "제재 확대", "제재 대상", "제재 명단", "자산 동결", "거래 금지",
        "수출 금지", "수출 금지령", "수출 통제 시행", "2차 제재", "블랙리스트",
    ],
    "earnings": [
        "multi-year", "long-term", "long-term guidance", "multi-year guidance",
        "structural margin", "margin structure", "restructuring", "business model shift",
        "capex plan", "multi-year forecast",
        "중장기", "장기", "중장기 가이던스", "장기 가이던스",
        "구조적 마진", "마진 구조", "구조조정", "사업 재편",
        "설비투자 계획 변경", "투자 계획 변경", "중장기 전망", "장기 전망", "다년 전망",
    ],
    "security": [
        "mandatory", "required", "regulatory framework", "new framework",
        "mandatory standards", "critical infrastructure",
        "의무", "의무화", "필수", "강제", "규제 체계", "새 기준",
        "표준 의무", "법적 의무", "핵심 인프라", "중요 인프라",
    ],
}

SANCTIONS_EVIDENCE_KEYWORDS = [
    "제재", "동결", "거래 금지", "거래금지", "블랙리스트", "수출통제", "shadow fleet", "assets frozen",
    "sanction", "sanctions", "export control", "asset freeze",
]

MARKET_DEMAND_EVIDENCE_KEYWORDS = [
    "판매", "수요", "출하", "주문", "재고", "가격", "유가",
    "sales", "demand", "shipments", "deliveries", "orders", "inventory", "price", "oil price",
]

SECURITY_EVIDENCE_KEYWORDS = [
    "격추", "위협", "드론", "공격", "침해", "유조선", "해협 봉쇄", "해협봉쇄",
    "attack", "breach", "drone", "threat", "tanker", "strait blockade",
]

DEDUPE_NOISE_WORDS = {  # 중복 판정에서 의미 적은 노이즈 단어
    "bold", "little", "recovery", "shock", "inside", "first", "new", "top", "best",
    "strategy", "how", "why", "what", "where", "when", "show", "showcase", "unveils",
    "exclusive", "breaking", "update", "latest", "years", "after", "cornerstone", "become",
    "reuters", "bloomberg", "ft", "wsj", "financial", "times", "wall", "street", "journal",
    "연합뉴스", "매일경제", "한국경제", "서울경제", "머니투데이", "중앙일보", "동아일보",
    "한겨레", "경향신문", "techcrunch", "verge",
    # 한국어 완곡/서술 조각
    "유지", "혐의", "제출", "밝힘", "밝히", "밝혔", "전망", "예상", "가능", "가능성",
    "논의", "검토", "계획", "예정", "추진", "관련", "대한", "대해", "위해", "통해",
    "등", "등의", "등을", "등은", "수", "것", "부분", "사실", "이날", "이번", "지난", "최근",
    "현재", "향후", "추가", "이미", "계속",
    "전격", "전격적", "전격적으로", "깜짝", "전면", "전면적", "전면적으로",
    "전면적인", "대대적", "대대적으로", "대대적", "대대적인",
    "긴급", "긴급히", "긴급하게", "긴급한",
    "신속", "신속히", "신속하게", "신속한",
    "즉시", "즉각", "즉각적", "즉각적으로", "즉시적",
    "전면", "전면적으로", "전면적", "전면적인",
    "전폭", "전폭적", "전폭적으로",
    "전방위", "전방위적", "전방위적으로",
    "대규모", "대규모로", "대규모의",
    "대폭", "대폭적", "대폭적으로", "대폭의",
    "대거", "대거로", "대거의",
    "본격", "본격적", "본격적으로", "본격적인",
    "전면전", "전면전적", "전면전적으로",
    "강력", "강력히", "강력하게", "강력한",
    "강경", "강경히", "강경하게", "강경한",
    "전격적으로", "전격적", "전격적인",
    "급격", "급격히", "급격하게", "급격한",
    "급속", "급속히", "급속하게", "급속한",
    "대폭적으로", "대폭적", "대폭적인",
    "재차", "다시", "또다시", "재차로",
    "새롭게", "새로운", "새로", "새롭게",
    "본격화", "본격화된", "본격화로",
    "급증", "급증세", "급증한", "급증하며",
    "급감", "급감세", "급감한", "급감하며",
}

EMOTIONAL_DROP_KEYWORDS = ["참사", "충격", "분노", "논란", "폭로"]  # 감정 유발성 키워드 드롭
DROP_CATEGORIES = {"사건", "연예"}  # 카테고리 기준 즉시 제외

MONTH_TOKENS = {  # 날짜 토큰 정규화/필터링용 월 문자열
    "jan", "january", "feb", "february", "mar", "march", "apr", "april", "may", "jun", "june",
    "jul", "july", "aug", "august", "sep", "sept", "september", "oct", "october", "nov",
    "november", "dec", "december"
}

LONG_IMPACT_SIGNALS = {"policy", "sanctions", "earnings", "security"}  # 장기 영향 가능 신호(트리거 기반)
MEDIA_SUFFIXES = ("일보", "신문", "뉴스", "방송", "미디어", "tv", "TV")  # 언론사명 접미사 추정

INCREMENTAL_STAGE_TOKENS = {
    "승인", "확정", "완료", "체결", "합의", "서명", "발효", "공포", "가결", "부결",
    "판결", "기소", "입건", "선고", "수사", "조사", "제재", "해제", "종결", "종료",
    "중단", "재개", "착수", "개시", "철회", "취소", "연기", "보류", "발표", "공시",
    "approval", "approved", "confirm", "confirmed", "finalized", "finalise", "passed",
    "completed", "signed", "verdict", "indicted", "charged", "sentenced", "filed",
    "launched", "halted", "suspended", "resumed", "withdrawn", "canceled", "announced",
}

INCREMENTAL_RESULT_TOKENS = {
    "결과", "실적", "실적발표", "실적 발표", "결과 발표",
    "매출", "매출액", "영업이익", "순이익", "이익", "손실", "손익",
    "가이던스", "전망", "수익", "흑자", "적자", "마진", "점유율",
    "출하", "출하량", "판매", "판매량", "수주", "수주액",
    "earnings", "results", "guidance", "revenue", "profit", "loss", "margin", "share",
    "shipments", "deliveries", "sales", "eps", "ebitda", "backlog", "orders",
}

NUMERIC_UNIT_ALIASES = {
    "%": "pct",
    "퍼센트": "pct",
    "percent": "pct",
    "bp": "bp",
    "bps": "bp",
    "원": "krw",
    "원화": "krw",
    "달러": "usd",
    "불": "usd",
    "usd": "usd",
    "$": "usd",
    "us$": "usd",
    "eur": "eur",
    "유로": "eur",
    "€": "eur",
    "gbp": "gbp",
    "파운드": "gbp",
    "£": "gbp",
    "jpy": "jpy",
    "엔": "jpy",
    "¥": "jpy",
    "천만원": "천만",
    "백만원": "백만",
    "만원": "만",
    "억원": "억",
    "조원": "조",
    "억": "억",
    "조": "조",
    "만": "만",
    "천": "천",
    "백": "백",
    "k": "k",
    "m": "m",
    "b": "b",
    "bn": "b",
    "t": "t",
    "million": "m",
    "billion": "b",
    "trillion": "t",
}

# 같은 언론사(또는 같은 계열)의 표기 변형 -> 대표 이름. 키는 소문자·공백 정리 후 비교한다.
SOURCE_ALIASES = {
    "연합": "연합뉴스", "연합뉴스tv": "연합뉴스", "연합뉴스 한민족센터": "연합뉴스",
    "연합인포맥스": "연합뉴스", "yonhap news agency": "연합뉴스",
    "중앙": "중앙일보", "조선": "조선일보", "동아": "동아일보",
    "mtn 머니투데이방송": "머니투데이", "mtn": "머니투데이",
    "sbs biz": "SBS", "news.sbs.co.kr": "SBS", "mylovekbs": "KBS", "imnews": "MBC",
    "thomson reuters": "Reuters", "reuters.com": "Reuters",
    "the wall street journal": "WSJ", "wall street journal": "WSJ",
    "the new york times": "NYT", "new york times": "NYT",
    "wired": "Wired", "cnbc": "CNBC", "zdnet korea": "ZDNet Korea",
    "매일경제 마켓": "매일경제", "kbs 뉴스": "KBS", "ytn 사이언스": "YTN", "afp.com": "AFP",
    "goldman sachs": "Goldman Sachs", "goldman sachs (global research)": "Goldman Sachs",
    "goldman sachs asset management": "Goldman Sachs",
}


def normalize_source_name(source_name: str) -> str:
    """언론사 이름을 대표 이름으로 정리한다 (언론사별 상한·등급 판정 키 겸 화면 표시용).

    예전에는 첫 단어만 남기고 "일보/신문/뉴스" 접미사를 잘라 "연합", "중앙", "전자", "The"처럼
    표시됐고, "The Verge"가 "The Wall Street Journal"과 같은 키("the")로 묶여 A등급이 됐다.
    지금은 전체 이름을 유지하고, 방송 계열 "TV" 접미사와 SOURCE_ALIASES 의 표기 변형만 합친다.
    """
    if not source_name:
        return ""
    text = re.sub(r"\s+", " ", str(source_name)).strip()
    if not text:
        return ""
    alias = SOURCE_ALIASES.get(text.lower())
    if alias:
        return alias
    stripped = re.sub(r"\s*tv$", "", text, flags=re.IGNORECASE).strip()
    if stripped and stripped != text:
        return SOURCE_ALIASES.get(stripped.lower(), stripped)
    return text
