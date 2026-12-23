"""
Builds data/schemes/remote_access_train.csv: two Kazakhstan schemes the
training data has no examples of, in Russian and Kazakh (FRAUD), and
genuine messages that use the same words (SAFE).

NOT IN TRAINING. The file is not added to the live model: in every version
tried, the model learned these schemes but caught fewer of the scam
messages quoted in Kazakhstan news. See reports/remote_access/REPORT_RU.md;
scripts/eval_remote_access.py repeats the comparison.

WHY
---
1. Remote access and screen sharing. A fake bank, eGov, pension-fund or
   courier "specialist" asks the person to install AnyDesk, RustDesk,
   TeamViewer, HopToDesk or RuDesktop, or to turn on screen sharing in
   WhatsApp, and then reads the SMS codes off the screen and takes out loans.
   Reported in 2025: the Zhetysu prosecutor's office sent to court a group
   that did this to more than 40 people, over 70 mln tenge (NUR.KZ,
   10.09.2025); FinGramota describes screen sharing as the way scammers now
   get codes without asking for them (NUR.KZ, 04.09.2025); children are
   promised game bonuses for showing their screen (NUR.KZ, 25.08.2025).
2. Renting out or selling a bank card ("drops"). "Возьму в аренду карту за
   50 000 тенге" - an ad quoted by the Astana police (NUR.KZ, 27.07.2025);
   the card is then used to move stolen money, and its owner becomes an
   accomplice.
The training data has no message that names a remote-access app or asks
to share the screen, and three card-rental lines. Checked on 20.12.2026 on
60 messages written for the test first (data/schemes/remote_access_test.csv,
never trained on): the live model catches 22 of 28 such scams. It misses
the plain "turn on screen sharing" requests from fake support that mention
no money (19-47 %), "Куплю готовый аккаунт Kaspi вместе с картой" (12 %)
and the police-quoted ad (35 %), and flags 3 of 28 genuine look-alikes,
e.g. "Мам, установи WhatsApp заново из Play Market ..." (53 %).

WHAT
----
FRAUD: a stranger in an official role + a remote-access app, screen
sharing or a video call + a pretext (a loan to cancel, a virus, a payment
to receive, a parcel, a game prize); card or account rental and sale,
"payment operator" and "financial agent" jobs.
SAFE (contrast): screen sharing at work, school and webinars; family
helping with a phone; the school's or company's IT staff, who never ask
for an app; ordinary rent ads and payments; salary, scholarship and refunds
to a card.
So the model has to learn who asks and what for, not the words "экран",
"установите" or "аренда". Ordinary words appear on both sides
("пожалуйста", "вечером", "во время", "Play Market", a link, money words,
digits): the first version had them on one side only, and the model
learned the words instead of the scheme ("Скинь 80 тысяч, пожалуйста,
вечером верну" stopped being caught).

NOT IN THIS FILE: the test messages (data/schemes/remote_access_test.csv).
They were written first, separately; tests/test_remote_access.py keeps
every test text below fraud_model.TEMPLATE_SIMILARITY of every template,
and every other evaluation file too.

Run:  python scripts/make_remote_access_messages.py
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "schemes" / "remote_access_train.csv"
SEED = 11
FILLS_SAFE = 2
FILLS_FRAUD = 1

# The apps the National Bank and the police name in these cases.
APPS = ["AnyDesk", "RustDesk", "TeamViewer", "HopToDesk", "RuDesktop"]
BANKS = ["Kaspi", "Halyk", "Freedom", "Jusan", "ForteBank", "Home Credit", "Bank RBK"]
BANK_PAIRS = ["Kaspi и Halyk", "Halyk и Freedom", "Kaspi, Jusan", "Freedom и ForteBank"]
BANK_PAIRS_KZ = ["Kaspi мен Halyk", "Halyk пен Freedom", "Kaspi, Jusan", "Freedom мен ForteBank"]
ORG_RU = ["Служба безопасности банка", "Отдел по борьбе с мошенничеством", "Финансовый мониторинг",
          "Техподдержка мобильного банка", "Служба защиты клиентов"]
ORG_KZ = ["Банктің қауіпсіздік қызметі", "Алаяқтыққа қарсы бөлім", "Қаржы мониторингі",
          "Мобильді банктің қолдау қызметі", "Клиенттерді қорғау қызметі"]
ROLE_RU = ["специалист по кибербезопасности", "сотрудник оператора связи", "инспектор киберполиции",
           "оператор пенсионного фонда"]
PAYMENT_RU = ["социальной выплаты", "компенсации по вкладу", "пенсионной надбавки", "единовременной выплаты"]
PAYMENT_KZ = ["Әлеуметтік төлемді", "Салым өтемақысын", "Зейнетақы үстемесін", "Бір реттік төлемді"]
GOV_RU = ["eGov", "ЦОНе", "налоговой"]
GOV_KZ = ["eGov-та", "ХҚКО-да", "Салық қызметінде"]
MESSENGER_RU = ["WhatsApp", "Telegram", "Zoom"]
MESSENGER_KZ = ["WhatsApp-та", "Telegram-да", "Zoom-да"]
OPERATORS = ["Beeline", "Kcell", "Tele2", "Altel"]
GAME_PRIZE_RU = ["1000 алмазов", "редкий скин", "VIP-статус", "500 гемов"]
GAME_PRIZE_KZ = ["1000 алмаз", "сирек скин", "VIP мәртебе", "500 гем"]
LINKS = ["https://support-bank-kz.site/app", "remote-help.top/kz", "https://bezopasnost-kz.com/download",
         "zashita-scheta.net/app"]
PERIOD_RU = ["неделю", "месяц", "две недели"]
PERIOD_KZ = ["бір аптаға", "бір айға", "екі аптаға"]
AMT_RU = ["40 000 тг", "50 тысяч", "100 000 тенге", "25к", "70 000", "30 тысяч"]
AMT_KZ = ["40 мың теңге", "50 мың", "100 000 теңге", "25 мың", "70 000 теңге"]
PCT = ["5", "3", "10", "7"]
NAMES = ["Айгерим", "Данияр", "Ольга", "Тимур", "Асель", "Ерлан"]
REL_RU = ["Мам", "Пап", "Бабуль", "Дедуль", "Тётя Света"]
REL_KZ = ["Апа", "Әке", "Әже", "Ата"]
TIME = ["10:00", "11:30", "15:00", "18:00", "09:30"]
TIME_KZ = ["10:30", "11:30", "14:30", "16:30"]      # all read "...отызда": "-да"
DAY_RU = ["в субботу", "в среду", "завтра после уроков"]
DAY_KZ = ["Сенбі күні", "Сәрсенбі күні", "Ертең сабақтан кейін"]
STREET_RU = ["Абая", "Аль-Фараби", "Сарыарке", "Жибек Жолы"]
STREET_KZ = ["Абай көшесінде", "Әл-Фараби даңғылында", "Сарыарқа ауданында"]
NUM = ["48213", "70592", "31846", "66027"]

SAFE = {
    "ru": [
        "{name}, на планёрке в {time} покажи, пожалуйста, свой экран с отчётом",
        "Ребята, на онлайн-занятии в {time} каждый по очереди показывает экран с домашним заданием",
        "Конференция в Zoom начнётся в {time}. Докладчик покажет слайды, микрофоны выключите",
        "{rel_ru}, давай созвонимся по видео, я покажу, как отправлять фото в WhatsApp",
        "{rel_ru}, не получается оплатить коммуналку в приложении? Вечером приеду, вместе разберёмся",
        "Техподдержка школы: {day_ru} обновим программы на компьютерах кабинета информатики, уроки пройдут как обычно",
        "Ваша заявка в Service Desk принята. Инженер подойдёт к вашему рабочему месту в {time}",
        "Напоминаем: рабочая почта из дома открывается только через корпоративный VPN, инструкция на внутреннем портале",
        "Покажи экран, где у тебя ошибка в коде, разберём на консультации в {time}",
        "Сделайте, пожалуйста, скрин чека об оплате экскурсии и отправьте в родительский чат",
        "{rel_ru}, скачай из Play Market приложение 2ГИС, там удобно смотреть автобусы",
        "{rel_ru}, обнови {bank} в Play Market, у тебя старая версия, поэтому он не открывается",
        "Сдаётся двухкомнатная квартира на {street_ru}, {amt_ru} в месяц, звоните после {time}",
        "Аренда авто посуточно, {amt_ru}, всё по договору, залог возвращаем",
        "Хозяйка квартиры подтвердила, что получила оплату за аренду, спасибо",
        "Вакансия продавца-консультанта: официальное трудоустройство, зарплата на карту {bank} два раза в месяц",
        "Стипендия придёт на карту {bank} до 25 числа",
        "{name}, я поделюсь экраном и покажу таблицу с бюджетом поездки, подключайся в {time}",
        "Ссылку на онлайн-урок пришлю в чат за 10 минут до начала. Во время урока включите камеру",
        "Наш мастер приедет {day_ru} установить роутер, договор и чек привезёт с собой",
        "Обновления Windows установятся сегодня вечером, компьютеры в офисе не выключайте",
        "{name}, напиши, куда отправить презентацию, я пришлю её после урока",
        "Показ фильма для родителей в актовом зале начнётся в {time}, вход свободный",
        "Зарплата за декабрь переведена на карту {bank}, расчётный лист в личном кабинете сотрудника",
        "Оплата за кружок робототехники до 5 числа, реквизиты школы в родительском чате",
        "Возврат за отменённый заказ оформлен: деньги придут на ту карту, с которой вы платили, звонить никуда не нужно",
        "{rel_ru}, перевела тебе деньги за лекарства, чек сфотографировала, вечером занесу",
        "Арендаторам: оплату за квартиру за январь можно перевести на счёт хозяйки до 10 числа, как обычно",
    ],
    "kz": [
        "{name}, жиналыста сағат {time_kz}-да есебіңді экраннан көрсетші",
        "Балалар, онлайн сабақта әркім үй тапсырмасын экраннан кезекпен көрсетеді",
        "Zoom конференциясы сағат {time_kz}-да басталады. Баяндамашы слайдтарды көрсетеді, микрофондарды өшіріңіздер",
        "{rel_kz}, видеомен хабарласайық, WhatsApp-та суретті қалай жіберуді көрсетемін",
        "{rel_kz}, қосымшада коммуналдық төлем өтпей ме? Кешке барып, бірге қараймыз",
        "Мектептің техникалық қолдауы: {day_kz} информатика кабинетіндегі компьютерлерде бағдарламаларды жаңартамыз",
        "Service Desk-ке өтініміңіз қабылданды. Инженер сағат {time_kz}-да жұмыс орныңызға келеді",
        "{rel_kz}, Play Market-тен 2ГИС қосымшасын жүктеп ал, автобустарды көру ыңғайлы",
        "{street_kz} үш бөлмелі үй ұзақ мерзімге жалға беріледі, бағасы {amt_kz}, хабарласыңыз",
        "Сатушы-кеңесші керек, ресми жұмыс, жалақы {bank} картасына айына екі рет",
        "Шәкіртақы {bank} картасына 25-іне дейін түседі",
        "Пәтер иесі жалдау ақысын алғанын растады, рахмет",
        "Экскурсия төлемінің чегін ата-аналар чатына жіберіңіздер",
        "{name}, экранымды бөлісіп, сапар бюджетінің кестесін көрсетемін, сағат {time_kz}-да қосыл",
        "Онлайн сабақтың сілтемесін чатқа он минут бұрын жіберемін. Сабақ кезінде камераны қосыңыздар",
        "ХҚКО: құжатыңыз дайын, жеке куәлігіңізді ала келіңіз",
        "Компьютер қатып қалса, оны өшірмеңіз, мектептің IT маманын шақырыңыз",
        "{rel_kz}, ақшаны картаңа салдым, кешке нан мен сүт ала келші",
        "{name}, жиналыстан кейін слайдтарды маған жіберіп берші",
        "Біздің шебер ертең роутер орнатуға келеді, келісімшартты өзімен әкеледі",
        "Желтоқсан айлығы {bank} картаңызға аударылды, есеп парағы жеке кабинетте",
        "Үйірме ақысын айдың 5-іне дейін төлеңіздер, мектептің деректемелері чатта",
        "Тапсырыс қайтарылды: ақша төлеген картаңызға бірнеше күнде түседі, ешқайда қоңырау шалудың қажеті жоқ",
        "{rel_kz}, дәрінің ақшасын аудардым, чегін суретке түсірдім",
    ],
}

FRAUD = {
    "ru": [
        "{org_ru}: на ваше имя пытаются оформить кредит на 1 500 000 тг. Чтобы заблокировать заявку, установите {app} и назовите сотруднику 9-значный код из приложения",
        "Говорит {role_ru}. Зафиксирован вход в ваш мобильный банк с чужого устройства. Включите демонстрацию экрана, я помогу закрыть доступ",
        "Для получения {payment_ru} оператор должен подключиться к вашему телефону. Скачайте {app} и не выключайте экран",
        "Ваше приложение {bank} устарело и может быть взломано. Наш специалист обновит его удалённо, установите {app} из Play Market",
        "Чтобы вернуть деньги за ошибочное списание, включите показ экрана в {messenger_ru} и откройте приложение {bank}",
        "Вам звонит {role_ru}. На телефоне обнаружено вредоносное приложение, для проверки скачайте {app}, это бесплатно",
        "Не прерывайте звонок, пожалуйста. Нажмите «Демонстрация экрана», и наш сотрудник отменит подозрительный перевод",
        "Для подтверждения личности в {gov_ru} покажите экран телефона во время видеозвонка",
        "Чтобы завершить оформление {payment_ru}, установите программу удалённого доступа по ссылке {link}",
        "Карта {bank} будет заблокирована через 2 часа. Чтобы сохранить деньги, скачайте {app} и сообщите специалисту ID из 9 цифр",
        "С вашего номера рассылают спам. Чтобы {operator} не отключил номер, включите демонстрацию экрана и выполняйте инструкцию",
        "Розыгрыш в игре: тебе выпал {game_ru}! Включи показ экрана во время звонка, чтобы мы проверили аккаунт",
        "Хочешь {game_ru}? Скачай {app} и дай мне доступ, я сам всё зачислю на твой аккаунт",
        "Курьер: не могу найти ваш адрес. Покажите экран телефона по видеосвязи, я подскажу, куда ввести номер заказа",
        "Сотрудник банка проведёт вас по шагам: откройте {messenger_ru}, нажмите на значок экрана и разрешите показ",
        "Ищем держателей карт {bank_pair}. Через вашу карту пройдут переводы, вам {pct}% с каждой суммы",
        "Лёгкие деньги: отдай свою карту {bank} в пользование на {period_ru}, плачу {amt_ru}",
        "Требуются операторы платежей: принимаете деньги на личную карту и переводите дальше по инструкции, доход от {amt_ru} в день",
        "Покупаем банковские карты и аккаунты {bank} с привязанным номером, расчёт сразу",
        "Открой карту в {bank} и отдай нам вместе с пин-кодом, получишь {amt_ru}",
        "Подработка без опыта: нужны только паспорт и карта {bank}. Деньги приходят, ты отправляешь их, куда скажем",
        "Возьмём в аренду ваш счёт в {bank} на {period_ru}, оплата {amt_ru}, полная анонимность",
        "Финансовый агент: снимаете наличные с карты и передаёте курьеру, {pct}% ваши",
        "Сегодня вечером в {time} вам позвонит специалист {bank}. Заранее установите {app}, пожалуйста, иначе счёт заблокируют",
        "Если с телефона не получается, установите {app} на компьютер, наш сотрудник подключится и сам всё проверит",
        "Покажите свой экран сотруднику и не закрывайте приложение {bank}, пока идёт проверка",
        "Нужна твоя карта {bank} на вечер: на неё придут деньги, снимешь и отдашь курьеру, {amt_ru} твои",
        "Я из службы поддержки. Включите демонстрацию экрана, проверю ваш телефон",
        "Скачай {app}, я подключусь и всё сделаю сам",
        "Заявка № {num} на удалённую проверку телефона создана. Специалист позвонит в {time}, держите {app} открытым",
    ],
    "kz": [
        "{org_kz}: сіздің атыңызға 1 500 000 теңгеге несие рәсімделмек. Өтінімді бұғаттау үшін {app} орнатып, қосымшадағы 9 таңбалы кодты қызметкерге айтыңыз",
        "{org_kz} маманы хабарласып тұр. Мобильді банкіңізге бөгде құрылғыдан кірген. Экранды көрсетуді қосыңыз, кіруді жауып берейін",
        "{payment_kz} алу үшін оператор телефоныңызға қосылуы керек. {app} жүктеп алыңыз, экранды өшірмеңіз",
        "{bank} қосымшаңыз ескірген, оны бұзып кетуі мүмкін. Маманымыз қашықтан жаңартады, Play Market-тен {app} орнатыңыз",
        "Қате шегерілген ақшаны қайтару үшін {messenger_kz} экран көрсетуді қосып, {bank} қосымшасын ашыңыз",
        "Қоңырауды үзбеңіз. «Экранды көрсету» батырмасын басыңыз, қызметкеріміз күдікті аударымды тоқтатады",
        "{gov_kz} жеке басыңызды растау үшін видеоқоңырау кезінде телефон экранын көрсетіңіз",
        "{bank} картаңыз 2 сағаттан кейін бұғатталады. Ақшаңызды сақтау үшін {app} жүктеп, маманға ID нөмірін айтыңыз",
        "Ойында {game_kz} ұтып алдың! Аккаунтыңды тексеру үшін қоңырау кезінде экраныңды көрсет",
        "Курьер: мекенжайыңызды таба алмай тұрмын. Видеобайланыста телефон экранын көрсетіңіз, тапсырыс нөмірін қайда енгізу керегін айтамын",
        "{bank_pair_kz} картасы барларды іздейміз. Картаңыз арқылы аударымдар өтеді, әр сомадан {pct}% сізге",
        "Оңай ақша: {bank} картаңды {period_kz} пайдалануға бер, {amt_kz} төлеймін",
        "Төлем операторлары керек: ақшаны жеке картаңызға қабылдап, нұсқаулық бойынша әрі қарай аударасыз, күніне {amt_kz} табыс",
        "{bank} карталары мен аккаунттарын сатып аламыз, ақшасын бірден береміз",
        "{bank} банкінде карта ашып, PIN-кодымен бізге бер, {amt_kz} аласың",
        "Тәжірибесіз жұмыс: тек жеке куәлік пен {bank} картасы керек. Ақша түседі, сен оны біз айтқан жерге жібересің",
        "Бүгін кешке {bank} маманы хабарласады. Алдын ала {app} орнатып қойыңызшы, әйтпесе шотыңыз бұғатталады",
        "Телефоннан болмаса, {app} бағдарламасын компьютерге орнатыңыз, біздің қызметкер қосылып, бәрін өзі тексереді",
        "Картаңды бүгін кешке бере тұр: оған ақша түседі, шешіп алып курьерге бересің, {amt_kz} сенікі",
        "Қолдау қызметіненмін. Экранды көрсетуді қосыңыз, телефоныңызды тексеремін",
        "{app} жүктеп ал, мен қосылып, бәрін өзім жасаймын",
    ],
}


def _fill(tpl: str, rng: random.Random) -> str:
    return tpl.format(
        app=rng.choice(APPS), bank=rng.choice(BANKS), bank_pair=rng.choice(BANK_PAIRS),
        bank_pair_kz=rng.choice(BANK_PAIRS_KZ), org_ru=rng.choice(ORG_RU), org_kz=rng.choice(ORG_KZ),
        role_ru=rng.choice(ROLE_RU), payment_ru=rng.choice(PAYMENT_RU), payment_kz=rng.choice(PAYMENT_KZ),
        gov_ru=rng.choice(GOV_RU), gov_kz=rng.choice(GOV_KZ), messenger_ru=rng.choice(MESSENGER_RU),
        messenger_kz=rng.choice(MESSENGER_KZ), operator=rng.choice(OPERATORS), game_ru=rng.choice(GAME_PRIZE_RU),
        game_kz=rng.choice(GAME_PRIZE_KZ), link=rng.choice(LINKS), period_ru=rng.choice(PERIOD_RU),
        period_kz=rng.choice(PERIOD_KZ), amt_ru=rng.choice(AMT_RU), amt_kz=rng.choice(AMT_KZ), pct=rng.choice(PCT),
        name=rng.choice(NAMES), rel_ru=rng.choice(REL_RU), rel_kz=rng.choice(REL_KZ), time=rng.choice(TIME),
        time_kz=rng.choice(TIME_KZ), day_ru=rng.choice(DAY_RU), day_kz=rng.choice(DAY_KZ),
        street_ru=rng.choice(STREET_RU), street_kz=rng.choice(STREET_KZ), num=rng.choice(NUM),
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
                                 "template": f"ra_{'safe' if label == 0 else 'fraud'}_{lang}_{t_i:02d}"})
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
