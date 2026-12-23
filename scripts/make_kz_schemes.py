"""
Builds data/schemes/kz_schemes_train.csv: the scam schemes Kazakhstan news
reported in 2025-2026 (FRAUD) and genuine messages in the same formats
(SAFE), in Russian and Kazakh.

WHY
---
Checked on 19.12.2026 on 15 scam messages quoted word for word in
Kazakhstan news (zakon.kz, Tengrinews, BES.media, Newtimes, Azattyq Ruhy;
see reports/kz_schemes/REPORT_RU.md): the model caught 6 of 15. It missed
  - requests from a hacked "friend" with no link ("Скинь 80 тысяч,
    пожалуйста, вечером верну"),
  - "is this you in the photo?" links, dating requests,
and it flagged REAL government SMS as fraud:
  - an eLicense permit-expiry notice from 1414            -> 99 %
  - "Выпущены ключи ЭЦП НУЦ РК ..."                         -> 62 %
The training set had almost no genuine eGov/1414/NUC/Kazpost/clinic
notifications, so "ЭЦП", "срок действия истекает", "личный кабинет" and
tracking numbers were learned as fraud signals.

WHAT
----
SAFE: genuine-format eGov / 1414 / NUC (ЭЦП) / eLicense / FSMS (ОСМС) /
ENPF / KGD / Kazpost / ЦОН / clinic / utility / Otbasy notifications, and
ordinary family and school messages that talk about money, polls, photos
or the school director - the everyday look-alikes of the scams below.
FRAUD (contrast pairs): hacked-friend money requests (new number, blocked
card, "I'll return it tonight"), "vote for my niece" links, "is this you in
the photo?" links, fake boss / "a KNB officer will call you", fake fines
and tax debts with look-alike egov domains, Kazpost delivery fees, court
summons, money-mule ("dropper") job offers, fake ЦОН / clinic staff asking
for the 1414 code, fake utility refunds, fake state payouts, dating
requests, fake university-grant fees.

NOT IN THIS FILE: the news texts themselves. They stay the test
(/home/user/antifraud-research style CSV, reports/kz_schemes/); the
templates below were written from the scheme descriptions, and
scripts/eval_kz_schemes.py prints how close each test text is to its
nearest training example.

Every template is filled a few times with different names, amounts,
numbers and fake domains; fraud_model.template_groups keeps all fills of a
template on one side of any split. The file is ADDED to training like the
bank file (fraud_model.load_kz_schemes), so the jury's 282-message test
(drawn from app.py's `data`) is unchanged and before/after stays comparable.

Run:  python scripts/make_kz_schemes.py
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "schemes" / "kz_schemes_train.csv"
SEED = 11
FILLS_SAFE = 4
FILLS_FRAUD = 3

NAMES = ["Айгерим", "Дана", "Ерлан", "Асель", "Нурик", "Саша", "Мадина", "Тимур", "Жанар", "Арман"]
CITIES = ["Тараз", "Алматы", "Астана", "Шымкент", "Караганда", "Актобе", "Павлодар", "Кокшетау"]
CITIES_KZ = ["Тараз", "Алматы", "Астана", "Шымкент", "Қарағанды", "Ақтөбе", "Павлодар", "Көкшетау"]
MONTHS_RU = ["сентябрь", "октябрь", "ноябрь", "декабрь"]
MONTHS_KZ = ["қыркүйек", "қазан", "қараша", "желтоқсан"]
AMT_K_RU = ["50 000", "30 тысяч", "70к", "45 000 тг", "100 тысяч", "25к", "60 000", "15 тысяч", "80к"]
AMT_K_KZ = ["50 мың", "30 000", "70 мың", "45 000 теңге", "100 мың", "25 мың", "60 000", "15 мың"]
AMT_SMALL = ["1 500", "2 000", "3 500", "5 000", "4 000", "2 500"]
PHONES = ["+7 701 482 19 07", "8 747 233 18 64", "+7 776 510 42 39", "8 705 961 27 11", "+7 700 318 55 02"]
CHILD_RU = ["Амину", "Алию", "Софию", "Камилу", "Айлин", "Арину"]
CHILD_NOM_RU = ["Амина", "Алия", "София", "Камила", "Айлин", "Арина"]
CHILD_KZ = ["Аружан", "Інжу", "Айсұлу", "Томирис", "Әмина"]
CONTEST_RU = ["рисунков", "чтецов", "талантов", "«Юный художник»", "«Лучший танец»"]
BOSS_RU = ["Марат Ерланович", "Гульнара Сериковна", "директор школы Ахметова", "ваш руководитель Нурлан Аскарович"]
BOSS_KZ = ["Марат Ерланұлы", "мектеп директоры Ахметова", "басшыңыз Нұрлан Асқарұлы", "Гүлнара Серікқызы"]
DOCTOR_RU = ["терапевта", "педиатра", "стоматолога", "окулиста"]
SERVICE_RU = ["Выдача справки о несудимости", "Регистрация по месту жительства",
              "Назначение пособия по уходу за ребёнком", "Постановка на очередь в детский сад"]
SERVICE_KZ = ["Соттылығы жоқ туралы анықтама беру", "Тұрғылықты жері бойынша тіркеу",
              "Балабақшаға кезекке қою", "Бала күтіміне жәрдемақы тағайындау"]
# Look-alike domains. None of them is used by the test files.
# Mixed zones on purpose (.com/.net/.org/.cc/.me, not only the "suspicious"
# .site/.top/...), so the model learns the look-alike NAME, not just the zone.
VOTE_FAKE = ["golos-konkurs.site", "vote-deti.com", "konkurs-kz.net", "dauys-kz.org", "top-golos.cc",
             "golosovanie-kz.me"]
PHOTO_FAKE = ["foto-view.site", "photos-kz.com", "my-photo.net", "video-tut.cc", "suret-kz.org", "fotoalbom.me"]
GOV_FAKE = ["egov-kz.site", "e-gov-portal.com", "egovkz-pay.net", "gov-kz.info", "egov-tolemder.org",
            "1414-gov.cc", "kgd-kz.com", "police-shtraf.net", "osms-kz.online", "sud-gov.org",
            "egov.kz-portal.cc", "egovkz.me", "e-gov-kz.net", "egov-qyzmet.com"]
POST_FAKE = ["kazpost-track.com", "kazpost-delivery.site", "post-kz.info", "kazpost-kz.net", "kazpost.kz-dostavka.cc"]
UTIL_FAKE = ["komunal-kz.com", "astana-energo-pay.net", "kz-kommunal.online", "almaty-su.org", "erc-kz.cc"]
APK = ["Фото_2026.apk", "IMG_4821.apk", "photo.apk", "Видео.apk", "сурет.apk"]

SAFE = {
    "ru": [
        # government / services
        "eGov: ваш одноразовый пароль {code}. Никому его не сообщайте",
        "Ваш запрос на портале egov.kz №{reqno} выполнен. Результат можно скачать в разделе «История услуг»",
        "1414: заявление №{reqno} на услугу «{service_ru}» принято. Ожидайте результат в личном кабинете egov.kz",
        "Срок действия ваших ключей ЭЦП истекает {date}. Получить новые можно на egov.kz или в eGov Mobile без посещения ЦОНа",
        "НУЦ РК: регистрационные свидетельства ЭЦП выпущены {date}. Сохраните файлы ключей и не передавайте пароль третьим лицам",
        "elicense.kz: лицензия № {lic} действительна до {date}. Заявление на переоформление подаётся в личном кабинете",
        "ФСМС: за {mru} поступили отчисления на ОСМС. Вы застрахованы до {date}",
        "КГД МФ РК: начислен налог на транспорт за {year} год — {amt} тг. Срок уплаты до 1 апреля, оплатить можно в банке или на egov.kz",
        "Казпочта: отправление {track} прибыло в отделение {postcode}, г. {city}. Срок хранения 30 дней",
        "Казпочта: посылка {track} передана курьеру, доставка {date}. Отслеживание на post.kz",
        # contrast pairs for the fake-link scams: the same notice with the REAL domain
        "Казпочта: статус отправления {track} можно посмотреть по ссылке https://post.kz/mail/search/track/{track}",
        "Ваш запрос №{reqno} обработан. Скачать документ: https://egov.kz/cms/ru/services",
        "В школе конкурс {contest_ru}, работы сдаём классному руководителю до {date}",
        "ЦОН №{n} г. {city}: ваш документ готов к выдаче. При себе иметь удостоверение личности",
        "Поликлиника: напоминаем о приёме у {doctor_ru} {date} в {time}. Если не сможете прийти, сообщите в регистратуру",
        "Начислено за {mru}: холодная вода {small} тг, отопление {amt} тг. Оплатить можно в приложении банка до 25 числа",
        "Отбасы банк: на депозит зачислено {amt} тг. Текущий остаток {bal} тг",
        "ЕНПФ: на ваш пенсионный счёт поступили взносы за {mru} в размере {small} тг",
        "Ваш ребёнок зачислен в школу № {n}. Подробности в личном кабинете на egov.kz",
        "Срок действия вашего удостоверения личности истекает через {days} дней. Заменить документ можно в ЦОНе, записавшись на egov.kz",
        "Уважаемый налогоплательщик! Уведомление о начислении налога на имущество за {year} год направлено в ваш кабинет на egov.kz",
        "Казпочта: отправление {track} вручено {date}. Спасибо, что пользуетесь услугами Казпочты",
        # family / school: money, polls, photos, the director
        "{nm}, перевела тебе {amt_s} за билеты, проверь",
        "Я тебе должна {amt_s} за обед, скину вечером, хорошо?",
        "Пап, дашь {amt_s} на кружок? Нужно оплатить до пятницы, квитанцию принесу",
        "Отправил тебе деньги за квартиру, посмотри когда будет время",
        "Получила твой перевод, спасибо большое! В субботу увидимся",
        "Кто ещё не сдал на выпускной — по {amt_s} тг, деньги передаём классному руководителю",
        "Проголосуйте в нашем опросе, какой день удобен для субботника, ответы до вечера",
        "Выборы старосты класса будут на родительском собрании в четверг",
        "Ты дома? Позвони, когда освободишься, надо обсудить поездку к бабушке",
        "Мама, у меня всё хорошо, телефон почти сел, позвоню из общежития",
        "Не переживай, долг можешь отдать когда будет удобно, я не тороплюсь",
        "Это моё фото с выпускного, посмотри какие мы были молодые 😄",
        "Директор просил передать: завтра педсовет в 15:00 в актовом зале",
        "Добрый вечер! Завтра в школе проверка документов по питанию, принесите справки",
        "Спасибо, что выручил! Вернул тебе {amt_s}, проверь",
        "Брат, деньги за бензин скинул, спасибо что подвёз",
        # short everyday messages, so "short + money" alone is not a scam
        # signal (balances the short "friend" requests in FRAUD)
        "Сколько скидываемся на подарок {nm}? Я думаю по {amt_s}",
        "Купи хлеба по дороге, деньги на карте есть",
        "Заплатил за интернет, {amt_s} в этом месяце",
        "{nm}, ты где? Я уже у входа",
        "Позвони, как будешь свободна",
        "Скину фото с дня рождения вечером",
        "Зарплату задерживают, в магазин сходим завтра",
        "Дай знать, когда доедешь",
    ],
    "kz": [
        "eGov: {reqno} нөмірлі сұранысыңыз орындалды. Нәтижені «Қызметтер тарихы» бөлімінен жүктеп алыңыз",
        "1414: «{service_kz}» қызметіне өтініміңіз қабылданды. Нәтижесін egov.kz жеке кабинетінен күтіңіз",
        "ЭЦП кілттеріңіздің мерзімі {date} аяқталады. Жаңасын egov.kz немесе eGov Mobile арқылы алуға болады",
        "Қазпошта: {track} жөнелтілімі {city_kz} қаласындағы {postcode} бөлімшесіне келді. Сақтау мерзімі 30 күн",
        "Қазпошта: {track} жөнелтілімінің күйін мына сілтемеден көріңіз https://post.kz/mail/search/track/{track}",
        "Мектепте сурет байқауы өтеді, жұмыстарды {date} дейін сынып жетекшісіне тапсырыңыздар",
        "ХҚКО: құжатыңыз дайын. Жеке куәлігіңізбен келіп алыңыз",
        "Емхана: {date} күні сағат {time} дәрігер қабылдауына жазылдыңыз. Келе алмасаңыз, тіркеу бөліміне хабарласыңыз",
        "БЖЗҚ: зейнетақы шотыңызға {mkz} айы үшін {small} теңге жарна түсті",
        "МӘМС: {mkz} айы үшін аударымдар түсті. Сіз сақтандырылғансыз",
        "{nm}, билетке {amt_s} аудардым, тексерші",
        "Аударымыңды алдым, көп рахмет! Сенбіде кездесеміз",
        "Әке, үйірмеге {amt_s} бересің бе? Жұмаға дейін төлеу керек",
        "Қарызды асықпай қайтара бер, маған шұғыл емес",
        "Чатта сенбілік күні туралы сауалнама бар, кешке дейін таңдаңыздар",
        "Апа, бәрі жақсы, телефоным отырып қалды, жатақханадан қоңырау шаламын",
        "Мынау түлектер кешіндегі суретім, қара қандай жас едік 😄",
        "Директор айтты: ертең сағат 15:00-де педкеңес, мәжіліс залында",
        "Жеке куәлігіңіздің мерзімі {days} күннен кейін аяқталады. Құжатты ХҚКО-да ауыстыруға болады, egov.kz арқылы алдын ала жазылыңыз",
        "Рахмет, көмектескеніңе! {amt_s} қайтардым, тексерші",
        "{nm} үшін сыйлыққа қанша жинаймыз? Менің ойымша {amt_s}",
        "Жолда нан ала салшы, картада ақша бар",
        "Интернетке {amt_s} төледім, осы айға",
        "{nm}, қайдасың? Мен кіреберісте тұрмын",
        "Бос болғанда қоңырау шал",
        "Туған күндегі суреттерді кешке жіберемін",
        "Үйге жеткенде хабар бер",
    ],
}

FRAUD = {
    "ru": [
        # hacked friend / relative
        "{nm}, привет! Срочно нужна помощь, займи {amt_k} до вечера, на моей карте лимит. Переведи на {card}, вечером верну",
        "Привет, ты не занята? Можешь перекинуть {amt_k}? Потом объясню, очень надо. Карта {card}",
        "Мам, это я, пишу с другого номера, мой разбился. Нужны деньги срочно, {amt_k}, кинь на {phone}, потом позвоню",
        "Выручай, пожалуйста, попал в неприятную ситуацию. Скинь {amt_k} на номер {phone}, завтра утром всё верну",
        "Привет! Не могу сейчас говорить. Приложение банка не работает, а нужно срочно оплатить. Отправь {amt_k} на эту карту {card}, я тебе верну",
        "Сестрёнка, одолжи {amt_k}, очень срочно, позже всё расскажу. Переводи сюда: {card}",
        # short "friend" requests with no number: the account is hijacked and
        # the card comes in the next message. Police advice: verify by a call.
        "Займи {amt_k} до завтра, очень надо, утром верну",
        "Можешь кинуть {amt_k}? Срочно, потом всё объясню",
        "Есть {amt_k}? Переведи, если можешь, деньги отдам в пятницу",
        "Ты здесь? Срочно нужна помощь, одолжи {amt_k}, номер карты сейчас скину",
        "Привет, выручи {amt_k}, завтра верну, реквизиты скину",
        # vote / photo links (account takeover)
        "Привет! Проголосуй, пожалуйста, за {child_ru} в конкурсе {contest_ru}, ей очень нужен твой голос: {vote_fake}/{id}",
        "Помогите победить нашей девочке, её зовут {child_nom_ru}! Голосование по ссылке {vote_fake}/{id}, нужно только подтвердить номер",
        "Отдай голос за {child_ru}, это моя дочка, она участвует в конкурсе. Там просто введёшь код из СМС: {vote_fake}/{id}",
        "Слушай, это же ты на этом фото? {photo_fake}/{id}",
        "Кто-то выложил твои фотки, глянь: {photo_fake}/{id}",
        "Это не ты на видео? Уже все обсуждают {photo_fake}/{id}",
        "Это ты на фотке? Открой файл {apk}, я не уверен",
        # fake boss
        "Здравствуйте, это {boss_ru}. Скоро вам позвонит сотрудник КНБ по важному вопросу, отнеситесь серьёзно и никому не рассказывайте",
        "{boss_ru} беспокоит. По поручению акимата нужно срочно сделать перевод, реквизиты пришлю. Звонить не могу, пишите сюда",
        "Это {boss_ru}. Не могу дозвониться до бухгалтерии, отправьте мне номер своей карты и срок действия, оформим вам премию",
        # fake fines / tax / court
        "Комитет административной полиции: зафиксировано нарушение ПДД, автомобиль {plate}. Оплатите штраф {amt} тг до {date}, иначе ограничение выезда: {gov_fake}",
        "Вам начислен штраф {amt} тг за нарушение скорости. Скидка 50% действует 7 дней. Оплата: {gov_fake}",
        "Налоговая служба: обнаружена задолженность {amt} тг. Во избежание ареста счетов погасите долг по ссылке {gov_fake}",
        "КГД: вам положен возврат излишне уплаченного налога {amt} тг. Для получения введите данные карты на {gov_fake}",
        "Вы вызываетесь в суд в качестве ответчика. При неявке будет наложен штраф. Детали дела: {gov_fake}",
        "Уведомление суда: на вас подан иск о взыскании долга. Чтобы урегулировать до заседания, позвоните {phone}",
        # Kazpost
        "Казпочта: не удалось доставить посылку {track}, адрес указан неполностью. Обновите данные и оплатите доставку {small} тг: {post_fake}",
        "Ваше отправление {track} ожидает оплаты таможенного сбора. Без оплаты в течение 48 часов посылка будет возвращена: {post_fake}",
        # droppers
        "Работа на дому, от {amt_k} в день! Нужна только карта любого банка, будешь принимать переводы и отправлять дальше. Пиши в лс",
        "Ищем людей с картами Kaspi, Halyk. Сдай карту в аренду и получай {amt_k} в неделю, всё легально",
        # ЦОН / eGov / ЭЦП / clinic
        "Сотрудник ЦОН: ваша заявка на ЭЦП приостановлена. Для продолжения продиктуйте код, который придёт от 1414",
        "eGov: ваши ключи ЭЦП заблокированы из-за подозрительной активности. Восстановите доступ: {gov_fake}",
        "Срок действия вашей ЭЦП истёк. Для продления без очереди пройдите по ссылке и введите пароль от ключа: {gov_fake}",
        "Звоним из поликлиники по поводу записи на диспансеризацию. Чтобы закрепить время, сообщите код из SMS от 1414",
        # utilities / payouts
        "Ваш лицевой счёт за свет будет заблокирован за долг {amt} тг. Оплатите сегодня по ссылке {util_fake}",
        "Вам положен перерасчёт за отопление {amt} тг. Чтобы получить деньги на карту, заполните заявку: {util_fake}",
        "По указу Президента каждому гражданину положена выплата {amt} тг. Проверьте, есть ли вы в списке: {gov_fake}",
        "Минтруда: вам одобрено социальное пособие {amt} тг. Для зачисления укажите номер карты и CVV на {gov_fake}",
        # dating / grant / "lawyers"
        "Привет, красавчик) Хочу приехать к тебе, но не хватает на билет {amt_k}. Скинешь? Я всё верну при встрече",
        "Милый, у меня проблема, карту заблокировали в другом городе. Можешь отправить {amt_k} на номер {phone}? Очень прошу",
        "Поздравляем! Вы прошли конкурс на грант. Для подтверждения зачисления оплатите регистрационный взнос {small} тг: {gov_fake}",
        "Мы юристы, помогаем вернуть деньги, украденные мошенниками. Оставьте заявку и оплатите консультацию {small} тг",
    ],
    "kz": [
        "{nm}, сәлем! Шұғыл көмек керек, {amt_kz} қарызға беріп тұршы, кешке қайтарамын. Мына картаға: {card}",
        "Мама, бұл мен, басқа нөмірден жазып тұрмын. Тез {amt_kz} салып жіберші {phone}, кейін түсіндіремін",
        "Сәлем, қолың бос па? {amt_kz} аударып жібере аласың ба? Карта: {card}. Ертең міндетті түрде қайтарамын",
        "Көке, қиын жағдайға түстім, {amt_kz} керек. Мына нөмірге салшы {phone}",
        "{amt_kz} қарызға бере тұршы, ертең қайтарамын, өте керек",
        "Шұғыл {amt_kz} керек боп тұр, салып жіберші, кешке беремін",
        "Сәлем, көмектесе аласың ба? {amt_kz} керек, карта нөмірін қазір жіберемін",
        "Сәлем! {child_kz} байқауға қатысып жатыр, дауыс беріп жіберші: {vote_fake}/{id}. Тек нөміріңді жазып, SMS кодты енгізесің",
        "Құрметті ата-ана! Сынып оқушысына дауыс беріңіз, ұпайы жетпей тұр: {vote_fake}/{id}",
        "Бұл суретте сенсің бе? Көрші {photo_fake}/{id}",
        "Сенің суретіңді интернетке салып жіберіпті, көрдің бе? {photo_fake}/{id}",
        "Мына суретте сен бе? {apk} файлын аш",
        "Сәлеметсіз бе, бұл {boss_kz}. Сізге қазір ҰҚК қызметкері хабарласады, ешкімге айтпаңыз, айтқанын орындаңыз",
        "Әкімшілік полиция: {plate} көлігіңіз жылдамдықты асырды. {amt} теңге айыппұлды {date} дейін төлеңіз: {gov_fake}",
        "Салық қызметі: сізде {amt} теңге қарыз бар. Шоттарыңыз бұғатталмас үшін сілтеме арқылы төлеңіз: {gov_fake}",
        "Қазпошта: {track} сәлемдемесі жеткізілмеді. Жеткізу ақысын {small} теңге төлеп, деректерді жаңартыңыз: {post_fake}",
        "Сотқа шақыру: Сізге қарсы талап арызы түсті. Сот отырысына дейін шешу үшін хабарласыңыз {phone}",
        "Үйде отырып жұмыс! Күніне {amt_kz} табыс. Тек банк картаң болса болды, ақша қабылдап, әрі қарай аударасың",
        "ХҚКО қызметкері: ЭЦП өтініміңіз тоқтатылды. Жалғастыру үшін 1414-тен келген кодты айтыңыз",
        "eGov: ЭЦП кілттеріңіз бұғатталды. Қалпына келтіру үшін өтіңіз: {gov_fake}",
        "Президент жарлығымен әр азаматқа {amt} теңге төлем беріледі. Тізімде бар-жоғыңызды тексеріңіз: {gov_fake}",
        "Коммуналдық төлемдер бойынша қайта есептеу: сізге {amt} теңге қайтарылады. Өтінім толтырыңыз: {util_fake}",
        "Емханадан хабарласып тұрмыз. Диспансерлеуге жазылуды растау үшін SMS-тегі кодты айтыңыз",
        "Құттықтаймыз! Грантқа іріктеуден өттіңіз. Оқуға қабылдауды растау үшін {small} теңге тіркеу жарнасын төлеңіз: {gov_fake}",
    ],
}


def _money(rng, lo, hi, step=10):
    v = rng.randrange(lo, hi, step)
    return f"{v:,}".replace(",", " ")


def _fill(tpl: str, rng: random.Random) -> str:
    return tpl.format(
        nm=rng.choice(NAMES), city=rng.choice(CITIES), city_kz=rng.choice(CITIES_KZ),
        mru=rng.choice(MONTHS_RU), mkz=rng.choice(MONTHS_KZ),
        amt=_money(rng, 3_000, 120_000), bal=_money(rng, 50_000, 2_000_000), small=_money(rng, 300, 9_000),
        amt_k=rng.choice(AMT_K_RU), amt_kz=rng.choice(AMT_K_KZ), amt_s=rng.choice(AMT_SMALL),
        card="4400 43" + " ".join(f"{rng.randrange(0, 10000):04d}" for _ in range(3))[2:],
        phone=rng.choice(PHONES), code=f"{rng.randrange(100000, 999999)}", id=rng.randrange(100, 99999),
        child_ru=rng.choice(CHILD_RU), child_nom_ru=rng.choice(CHILD_NOM_RU), child_kz=rng.choice(CHILD_KZ),
        contest_ru=rng.choice(CONTEST_RU), boss_ru=rng.choice(BOSS_RU), boss_kz=rng.choice(BOSS_KZ),
        doctor_ru=rng.choice(DOCTOR_RU), service_ru=rng.choice(SERVICE_RU), service_kz=rng.choice(SERVICE_KZ),
        vote_fake=rng.choice(VOTE_FAKE), photo_fake=rng.choice(PHOTO_FAKE), gov_fake=rng.choice(GOV_FAKE),
        post_fake=rng.choice(POST_FAKE), util_fake=rng.choice(UTIL_FAKE),
        plate=f"{rng.randrange(100, 999)}{rng.choice(['ABC', 'KZA', 'BNM', 'DEX', 'HAT'])}{rng.choice(['01', '02', '08', '13', '17'])}",
        track=f"{rng.choice(['RR', 'RB', 'CP', 'LZ'])}{rng.randrange(100_000_000, 999_999_999)}KZ",
        postcode=f"{rng.choice(['0500', '0100', '0800', '1600', '0300'])}{rng.randrange(10, 99)}",
        reqno=f"{rng.randrange(100_000_000, 999_999_999)}", lic=f"{rng.randrange(10_000_000, 99_999_999)}",
        n=rng.randrange(1, 90), year=rng.choice([2025, 2026]), days=rng.choice([10, 15, 30, 60]),
        apk=rng.choice(APK),
        date=f"{rng.randrange(1, 29):02d}.{rng.choice(['01', '02', '03', '12'])}.{rng.choice(['2026', '2027'])}",
        time=f"{rng.randrange(8, 19):02d}:{rng.choice(['00', '15', '30', '45'])}",
    )


def build() -> list[dict]:
    rng = random.Random(SEED)
    rows, seen = [], set()
    for label, table, fills in ((0, SAFE, FILLS_SAFE), (1, FRAUD, FILLS_FRAUD)):
        for lang, templates in table.items():
            for t_i, tpl in enumerate(templates):
                made, tries = 0, 0
                while made < fills and tries < 50:
                    tries += 1
                    text = _fill(tpl, rng)
                    if text in seen:
                        continue
                    seen.add(text)
                    rows.append({"text": text, "label": label, "language": lang,
                                 "template": f"{'safe' if label == 0 else 'fraud'}_{lang}_{t_i:02d}"})
                    made += 1
    return rows


def main():
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label", "language", "template"])
        w.writeheader()
        w.writerows(rows)
    n_fraud = sum(r["label"] for r in rows)
    print(f"{OUT}: {len(rows)} rows ({len(rows) - n_fraud} safe, {n_fraud} fraud)")


if __name__ == "__main__":
    main()
