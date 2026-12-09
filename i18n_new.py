"""Translations of the v6 additions: English -> (French, Arabic). "{}" marks a value."""
NEW = {
    # --- sidebar, scenarios
    "Aged sensors": ("Capteurs vieillis", "مستشعرات متقادمة"),
    "Poisoned alcohol sensor": ("Capteur d'alcool empoisonné", "مستشعر الكحول مسموم"),
    "Note for the next runs": ("Note pour les prochains essais", "ملاحظة للقياسات القادمة"),
    "saved with every run you start (for example: window open, coffee)":
        ("enregistrée avec chaque essai lancé (par exemple : fenêtre ouverte, café)",
         "تُحفظ مع كل قياس تبدؤه (مثلًا: النافذة مفتوحة، قهوة)"),
    "Use the subject's personal baseline": ("Utiliser la ligne de base personnelle du sujet", "استعمال الخط القاعدي الشخصي للشخص"),
    "measure a person after a meal a few times, then predictions are made relative to their own normal":
        ("mesurez une personne quelques fois après un repas, puis les prédictions sont faites par rapport à sa normale",
         "قِس الشخص بضع مرات بعد وجبة، ثم تُحسب التوقعات نسبةً إلى حالته الطبيعية"),
    "Sensor sensitivity left (%)": ("Sensibilité restante des capteurs (%)", "الحساسية المتبقية للمستشعرات (%)"),
    "ageing: all four sensors respond weaker": ("vieillissement : les quatre capteurs répondent moins", "الشيخوخة: تستجيب المستشعرات الأربعة بشكل أضعف"),
    "Poisoned (weakened) sensor": ("Capteur empoisonné (affaibli)", "مستشعر مسموم (ضعيف)"),
    "Its sensitivity left (%)": ("Sa sensibilité restante (%)", "حساسيته المتبقية (%)"),
    "for example after solvent vapour": ("par exemple après des vapeurs de solvant", "مثلًا بعد التعرض لأبخرة مذيب"),
    "Session (save and load)": ("Session (enregistrer et charger)", "الجلسة (حفظ وتحميل)"),
    "One file with your data, trained models, settings and alert log.":
        ("Un seul fichier avec vos données, modèles entraînés, réglages et journal d'alertes.",
         "ملف واحد يضم بياناتك والنماذج المدرَّبة والإعدادات وسجل التنبيهات."),
    "Save the whole session (.zip)": ("Enregistrer toute la session (.zip)", "حفظ الجلسة كاملة (.zip)"),
    "Load this session": ("Charger cette session", "تحميل هذه الجلسة"),
    "Backup saved:": ("Sauvegarde enregistrée :", "تم حفظ نسخة احتياطية:"),
    "The device did not become READY (check pump strength and dryness).":
        ("L'appareil n'est pas devenu PRÊT (vérifiez la puissance de la pompe et la sécheresse).",
         "لم يصبح الجهاز جاهزًا (تحقق من قوة المضخة وجفاف الغرفة)."),
    # --- alert
    "Sensor weaker than expected": ("Capteur plus faible que prévu", "المستشعر أضعف من المتوقع"),
    "{}: response is under half of what this sample type normally gives. Ageing or poisoning (solvent exposure) of the sensor, or a very weak sample.":
        ("{} : la réponse est inférieure à la moitié de ce que ce type d'échantillon donne normalement. Vieillissement ou empoisonnement (exposition à un solvant) du capteur, ou échantillon très faible.",
         "{}: الاستجابة أقل من نصف ما تعطيه هذه العيّنة عادةً. شيخوخة المستشعر أو تسمّمه (التعرض لمذيب)، أو عيّنة ضعيفة جدًا."),
    # --- demo
    "Auto-play all six steps (about 1 minute)": ("Lancer automatiquement les six étapes (environ 1 minute)", "تشغيل الخطوات الست تلقائيًا (حوالي دقيقة)"),
    "Stop auto-play": ("Arrêter la lecture automatique", "إيقاف التشغيل التلقائي"),
    # --- bench / explanations
    "Explain this prediction (SHAP)": ("Expliquer cette prédiction (SHAP)", "شرح هذا التوقع (SHAP)"),
    "Why": ("Pourquoi", "لماذا"),
    "With this person's own baseline:": ("Avec la ligne de base propre à cette personne :", "بالاعتماد على الخط القاعدي الخاص بهذا الشخص:"),
    "{} h since the last meal (likely {} to {} h)": ("{} h depuis le dernier repas (probablement {} à {} h)", "{} ساعة منذ آخر وجبة (غالبًا بين {} و{} ساعة)"),
    "push on the score (log-odds)": ("poids dans le score (log-cotes)", "الأثر على النتيجة (لوغاريتم الأرجحية)"),
    "Why this fasting estimate?": ("Pourquoi cette estimation du jeûne ?", "لماذا هذا التقدير لمدة الصيام؟"),
    "hours added or removed": ("heures ajoutées ou retirées", "ساعات مضافة أو مطروحة"),
    "log {}": ("log {}", "لوغاريتم {}"),
    "How to read this: each bar is one measurement feature. Red bars push the model towards this answer, blue bars push away from it, and the length is how strongly. The bars add up to the difference between this run and an average training run. SHAP explains what the model does, not why a body behaves this way.":
        ("Comment lire ceci : chaque barre est une caractéristique mesurée. Les barres rouges poussent le modèle vers cette réponse, les bleues l'en éloignent, et la longueur indique la force. Les barres s'additionnent pour donner l'écart entre cet essai et un essai d'entraînement moyen. SHAP explique ce que fait le modèle, pas pourquoi un corps se comporte ainsi.",
         "كيف تقرأ هذا: كل شريط يمثل خاصية قياس واحدة. الأشرطة الحمراء تدفع النموذج نحو هذه الإجابة والزرقاء تبعده عنها، والطول يدل على قوة الأثر. مجموع الأشرطة يساوي الفرق بين هذا القياس وقياس تدريب متوسط. يشرح SHAP ما يفعله النموذج، لا سبب سلوك الجسم."),
    "{} is higher than in an average training run": ("{} est plus élevé(e) que dans un essai d'entraînement moyen", "{} أعلى من قياس التدريب المتوسط"),
    "{} is lower than in an average training run": ("{} est plus faible que dans un essai d'entraînement moyen", "{} أقل من قياس التدريب المتوسط"),
    "{} (higher than average)": ("{} (plus élevé que la moyenne)", "{} (أعلى من المتوسط)"),
    "{} (lower than average)": ("{} (plus faible que la moyenne)", "{} (أقل من المتوسط)"),
    "The model chose {} mainly because": ("Le modèle a choisi {} surtout parce que", "اختار النموذج {} بشكل أساسي لأن"),
    "No single feature stands out for {}: the choice rests on many small differences.":
        ("Aucune caractéristique ne se détache pour {} : le choix repose sur de nombreuses petites différences.",
         "لا توجد خاصية بارزة وحدها لـ {}: القرار مبني على فروق صغيرة كثيرة."),
    "Pulling the other way:": ("Dans l'autre sens :", "في الاتجاه المعاكس:"),
    "{} adds {} h": ("{} ajoute {} h", "{} يضيف {} ساعة"),
    "{} removes {} h": ("{} retire {} h", "{} يطرح {} ساعة"),
    "The estimate is {} h. A typical training person scores {} h.":
        ("L'estimation est de {} h. Une personne d'entraînement typique obtient {} h.", "التقدير هو {} ساعة. الشخص النموذجي في التدريب يحصل على {} ساعة."),
    # --- data: compare two runs
    "Compare two runs": ("Comparer deux essais", "مقارنة قياسين"),
    "Run A": ("Essai A", "القياس A"), "Run B": ("Essai B", "القياس B"),
    "Difference B minus A (positive = B reacted more)": ("Différence B moins A (positif = B a réagi davantage)", "الفرق B ناقص A (موجب = تفاعل B أكثر)"),
    "difference (in typical spreads)": ("écart (en dispersions typiques)", "الفرق (بوحدات الانحراف المعتاد)"),
    "{} (A)": ("{} (A)", "{} (A)"), "{} (B)": ("{} (B)", "{} (B)"),
    "A": ("A", "A"), "B": ("B", "B"), "feature": ("caractéristique", "الخاصية"),
    "predicted sample": ("échantillon prédit", "العيّنة المتوقعة"), "confidence": ("confiance", "الثقة"),
    # --- subjects
    "personal estimate": ("estimation personnelle", "التقدير الشخصي"), "note": ("note", "ملاحظة"),
    "For this person the generic model is off by {} h on average and the model with their personal baseline by {} h.":
        ("Pour cette personne, le modèle général se trompe de {} h en moyenne et le modèle avec sa ligne de base personnelle de {} h.",
         "بالنسبة لهذا الشخص يخطئ النموذج العام بمتوسط {} ساعة، والنموذج المعتمد على خطه القاعدي الشخصي بمتوسط {} ساعة."),
    # --- models
    "What drives the model (SHAP)": ("Ce qui guide le modèle (SHAP)", "ما الذي يقود النموذج (SHAP)"),
    "SHAP shares the model's score between the features. Here: the average size of each feature's contribution over all your runs, for each class.":
        ("SHAP répartit le score du modèle entre les caractéristiques. Ici : la taille moyenne de la contribution de chaque caractéristique sur tous vos essais, pour chaque classe.",
         "يوزّع SHAP نتيجة النموذج على الخصائص. هنا: متوسط حجم مساهمة كل خاصية على جميع قياساتك، لكل صنف."),
    "average contribution": ("contribution moyenne", "المساهمة المتوسطة"),
    "Long bars are the features the model relies on most for that class. If a class relies on a feature you cannot explain physically (for instance humidity), be suspicious of it.":
        ("Les barres longues sont les caractéristiques sur lesquelles le modèle s'appuie le plus pour cette classe. Si une classe s'appuie sur une caractéristique que vous ne savez pas expliquer physiquement (par exemple l'humidité), méfiez-vous.",
         "الأشرطة الطويلة هي الخصائص التي يعتمد عليها النموذج أكثر لهذا الصنف. إذا اعتمد صنف على خاصية لا تستطيع تفسيرها فيزيائيًا (كالرطوبة مثلًا) فكن حذرًا."),
    "Can you trust the confidence? (calibration)": ("Peut-on se fier à la confiance ? (calibration)", "هل يمكن الوثوق بنسبة الثقة؟ (المعايرة)"),
    "confidence the model announced": ("confiance annoncée par le modèle", "الثقة التي أعلنها النموذج"),
    "share actually right": ("part de réponses réellement justes", "نسبة الإجابات الصحيحة فعلًا"),
    "The closer the line is to the dashed diagonal, the more honest the confidence.":
        ("Plus la ligne est proche de la diagonale en pointillés, plus la confiance est honnête.", "كلما اقترب الخط من القطر المتقطع كانت نسبة الثقة أصدق."),
    "Compare all models on every stress test": ("Comparer tous les modèles sur chaque test de robustesse", "مقارنة كل النماذج في كل اختبار إجهاد"),
    "Compare models": ("Comparer les modèles", "قارن النماذج"),
    "Training every model on every test...": ("Entraînement de chaque modèle sur chaque test...", "جارٍ تدريب كل نموذج على كل اختبار..."),
    "new people": ("nouvelles personnes", "أشخاص جدد"), "new days": ("nouveaux jours", "أيام جديدة"), "mouthwash": ("bain de bouche", "غسول الفم"),
    "model": ("modèle", "النموذج"),
    "Do richer features help?": ("Des caractéristiques plus riches aident-elles ?", "هل تفيد الخصائص الأغنى؟"),
    "Test extra features": ("Tester les caractéristiques supplémentaires", "اختبر الخصائص الإضافية"),
    "feature set": ("jeu de caractéristiques", "مجموعة الخصائص"), "n features": ("nb de caractéristiques", "عدد الخصائص"),
    "accuracy": ("précision", "الدقة"),
    "Sample-size planner": ("Planificateur de taille d'échantillon", "مخطط حجم العيّنة"),
    "How many volunteers do you need? This simulates studies of growing size several times and shows how accuracy and its spread change. It takes a few minutes.":
        ("De combien de volontaires avez-vous besoin ? Cela simule plusieurs fois des études de taille croissante et montre comment la précision et sa dispersion évoluent. Cela prend quelques minutes.",
         "كم متطوعًا تحتاج؟ يحاكي هذا دراسات متزايدة الحجم عدة مرات ويُظهر كيف تتغير الدقة وتشتتها. يستغرق بضع دقائق."),
    "Repeats per size": ("Répétitions par taille", "عدد التكرارات لكل حجم"),
    "Largest study (subjects)": ("Plus grande étude (sujets)", "أكبر دراسة (عدد الأشخاص)"),
    "Run the planner": ("Lancer le planificateur", "شغّل المخطط"),
    "number of subjects": ("nombre de sujets", "عدد الأشخاص"),
    "accuracy on new people": ("précision sur de nouvelles personnes", "الدقة على أشخاص جدد"),
    "fasting-time error (h)": ("erreur sur la durée de jeûne (h)", "خطأ مدة الصيام (ساعة)"),
    "Download one-page poster (print to PDF)": ("Télécharger l'affiche d'une page (imprimer en PDF)", "تنزيل ملصق من صفحة واحدة (اطبعه كـ PDF)"),
    "Predictor not trained: {}": ("Prédicteur non entraîné : {}", "لم يُدرَّب المتنبّئ: {}"),
    "mean |SHAP|": ("|SHAP| moyen", "متوسط |SHAP|"), "class": ("classe", "الصنف"),
    # --- pathways
    "Collect data first. Campaign tab, preset 'Pathway study'.":
        ("Collectez d'abord des données. Onglet Campagne, préréglage « Étude des voies ».", "اجمع بيانات أولًا. تبويب الحملة، الإعداد المسبق «دراسة المسارات»."),
    "Personal baseline": ("Ligne de base personnelle", "الخط القاعدي الشخصي"),
    "If each person is first measured shortly after a meal, subtracting that personal baseline can remove their individual offset. Does it help?":
        ("Si chaque personne est d'abord mesurée peu après un repas, soustraire cette ligne de base personnelle peut supprimer son décalage individuel. Est-ce utile ?",
         "إذا قِيس كل شخص أولًا بعد وجبة بوقت قصير، فإن طرح هذا الخط القاعدي الشخصي قد يزيل انزياحه الفردي. هل يفيد ذلك؟"),
    "Test the personal baseline": ("Tester la ligne de base personnelle", "اختبر الخط القاعدي الشخصي"),
    "Error without baseline": ("Erreur sans ligne de base", "الخطأ بدون خط قاعدي"),
    "Error with baseline": ("Erreur avec ligne de base", "الخطأ مع الخط القاعدي"),
    "{} h": ("{} h", "{} ساعة"),
    "true hours": ("heures réelles", "الساعات الفعلية"), "without baseline": ("sans ligne de base", "بدون خط قاعدي"),
    "with baseline": ("avec ligne de base", "مع الخط القاعدي"), "estimate": ("estimation", "التقدير"),
    # --- device link
    "sent": ("envoyé", "أُرسل"),
    "Saved to {}. Analyse them in the other tabs by setting the database file in the sidebar.":
        ("Enregistré dans {}. Analysez-les dans les autres onglets en indiquant ce fichier dans la barre latérale.",
         "حُفظت في {}. حلّلها في التبويبات الأخرى بتعيين ملف قاعدة البيانات في الشريط الجانبي."),
    "Could not reach the broker at {}:{} ({}). Is Mosquitto running?":
        ("Impossible de joindre le courtier à {}:{} ({}). Mosquitto est-il lancé ?", "تعذّر الوصول إلى الوسيط عند {}:{} ({}). هل Mosquitto يعمل؟"),
    # --- plain-language readings (explain.py)
    "{} scored best ({}) and {} worst ({}).": ("{} a obtenu le meilleur score ({}) et {} le pire ({}).", "حقق {} أفضل نتيجة ({}) وحقق {} أسوأها ({})."),
    "The gap is small, so the choice of algorithm matters less than the quality of the data.":
        ("L'écart est faible : le choix de l'algorithme compte moins que la qualité des données.", "الفرق صغير، فاختيار الخوارزمية أقل أهمية من جودة البيانات."),
    "The gap is large: the algorithms disagree, so check the data and the features before trusting any of them.":
        ("L'écart est grand : les algorithmes ne s'accordent pas ; vérifiez les données et les caractéristiques avant de vous fier à l'un d'eux.",
         "الفرق كبير: الخوارزميات لا تتفق، فتحقق من البيانات والخصائص قبل الوثوق بأي منها."),
    "All {} runs were assigned to the right class.": ("Les {} essais ont tous été affectés à la bonne classe.", "تم إسناد جميع القياسات ({}) إلى الصنف الصحيح."),
    "{} of runs are on the diagonal (correct).": ("{} des essais sont sur la diagonale (corrects).", "{} من القياسات على القطر (صحيحة)."),
    "The most frequent mistake: {} read as {} ({} runs). Those two classes have similar sensor patterns.":
        ("L'erreur la plus fréquente : {} lu comme {} ({} essais). Ces deux classes ont des profils de capteurs proches.",
         "أكثر الأخطاء تكرارًا: {} قُرئ على أنه {} ({} قياسًا). لهذين الصنفين أنماط مستشعرات متشابهة."),
    "Random split {} versus split by subject {}.": ("Découpage aléatoire {} contre découpage par sujet {}.", "التقسيم العشوائي {} مقابل التقسيم حسب الشخص {}."),
    "The gap is small: the model does not just memorise people.": ("L'écart est faible : le modèle ne se contente pas de mémoriser les personnes.", "الفرق صغير: النموذج لا يحفظ الأشخاص فقط."),
    "The gap is large: part of the accuracy comes from recognising people, so only trust the by-subject number.":
        ("L'écart est grand : une partie de la précision vient de la reconnaissance des personnes ; ne retenez que le chiffre par sujet.",
         "الفرق كبير: جزء من الدقة ناتج عن التعرف على الأشخاص، فثق فقط بالرقم المحسوب حسب الشخص."),
    "Trained on earlier days and tested on later ones: {}.": ("Entraîné sur les premiers jours et testé sur les suivants : {}.", "دُرّب على الأيام الأولى واختُبر على اللاحقة: {}."),
    "Day-to-day drift is not hurting much.": ("La dérive d'un jour à l'autre ne gêne pas beaucoup.", "الانجراف بين الأيام لا يضر كثيرًا."),
    "Drift between days costs accuracy: use a clean-air reference every day and retrain regularly.":
        ("La dérive entre les jours coûte de la précision : utilisez une référence d'air propre chaque jour et réentraînez régulièrement.",
         "الانجراف بين الأيام يكلّف دقة: استعمل مرجع هواء نظيف كل يوم وأعد التدريب بانتظام."),
    "With mouthwash or similar on the breath the score is {}.": ("Avec du bain de bouche ou similaire dans le souffle, le score est de {}.", "مع غسول فم أو ما يشبهه في الزفير تكون النتيجة {}."),
    "The model is robust to this confounder.": ("Le modèle résiste à ce perturbateur.", "النموذج متين أمام هذا العامل المشوِّش."),
    "The confounder fools the model: record it, exclude those runs, or ask volunteers to avoid it.":
        ("Le perturbateur trompe le modèle : notez-le, excluez ces essais ou demandez aux volontaires de l'éviter.",
         "العامل المشوِّش يخدع النموذج: سجّله أو استبعد تلك القياسات أو اطلب من المتطوعين تجنّبه."),
    "strong": ("solide", "قوي"), "moderate": ("modéré", "متوسط"), "weak": ("faible", "ضعيف"),
    "R² {} is a {} fit: the model explains {} of the differences in fasting time between runs.":
        ("R² {} est un ajustement {} : le modèle explique {} des différences de durée de jeûne entre les essais.",
         "قيمة R² {} تعني ملاءمة {}: يفسّر النموذج {} من الفروق في مدة الصيام بين القياسات."),
    "A typical estimate is off by {} h. This is cross-validated by subject, so it describes people the model never saw.":
        ("Une estimation typique se trompe de {} h. C'est validé par sujet, donc cela décrit des personnes que le modèle n'a jamais vues.",
         "يخطئ التقدير النموذجي بمقدار {} ساعة. التحقق هنا حسب الشخص، لذا يصف أشخاصًا لم يرهم النموذج من قبل."),
    "On emulated data it is optimistic because the simulator links fasting and sensors exactly.":
        ("Sur des données émulées c'est optimiste car le simulateur relie exactement jeûne et capteurs.", "على البيانات المحاكاة هذه النتيجة متفائلة لأن المحاكي يربط الصيام بالمستشعرات ربطًا دقيقًا."),
    "Calibration asks whether '90% sure' really means right 90% of the time.":
        ("La calibration demande si « sûr à 90 % » signifie vraiment juste 90 % du temps.", "تسأل المعايرة: هل «متأكد بنسبة 90٪» تعني فعلًا الصواب في 90٪ من الحالات؟"),
    "The average gap (ECE) is {} before and {} after calibration.":
        ("L'écart moyen (ECE) est de {} avant et {} après calibration.", "متوسط الفجوة (ECE) هو {} قبل المعايرة و{} بعدها."),
    "Calibration helped, so the model uses the calibrated probabilities.": ("La calibration a aidé : le modèle utilise donc les probabilités calibrées.", "أفادت المعايرة، لذلك يستعمل النموذج الاحتمالات المعايَرة."),
    "Calibration did not help here, so the original probabilities are kept.": ("La calibration n'a pas aidé ici : les probabilités d'origine sont conservées.", "لم تفد المعايرة هنا، لذلك أُبقيت الاحتمالات الأصلية."),
    "Without a personal baseline the fasting estimate is off by {} h on average; with each person's own baseline it is off by {} h.":
        ("Sans ligne de base personnelle, l'estimation du jeûne se trompe de {} h en moyenne ; avec la ligne de base de chaque personne, de {} h.",
         "بدون خط قاعدي شخصي يخطئ تقدير الصيام بمتوسط {} ساعة؛ ومع الخط القاعدي لكل شخص يخطئ بمتوسط {} ساعة."),
    "That is {} h better: people differ in how strongly they respond, and a baseline measured after a meal removes that offset.":
        ("C'est {} h de mieux : les personnes diffèrent par l'intensité de leur réponse, et une ligne de base mesurée après un repas supprime ce décalage.",
         "هذا أفضل بمقدار {} ساعة: يختلف الأشخاص في شدة استجابتهم، والخط القاعدي المقاس بعد وجبة يزيل هذا الانزياح."),
    "The baseline barely helps here, so people respond similarly.": ("La ligne de base aide à peine ici : les personnes répondent de façon similaire.", "الخط القاعدي لا يفيد تقريبًا هنا، فاستجابة الأشخاص متشابهة."),
    "With {} subjects the accuracy is {} (±{} between repeats); with {} it is {} (±{}).":
        ("Avec {} sujets la précision est de {} (±{} entre répétitions) ; avec {} elle est de {} (±{}).",
         "مع {} أشخاص تبلغ الدقة {} (±{} بين التكرارات)؛ ومع {} تبلغ {} (±{})."),
    "The score reaches 90% from {} subjects.": ("Le score atteint 90 % à partir de {} sujets.", "تصل النتيجة إلى 90٪ ابتداءً من {} أشخاص."),
    "The spread between repeats shows how much a small study can mislead you.": ("La dispersion entre répétitions montre à quel point une petite étude peut tromper.", "يُظهر التشتت بين التكرارات إلى أي مدى قد تضلّلك دراسة صغيرة."),
    "The extra features do not improve accuracy here: the 24 basic features already carry the information.":
        ("Les caractéristiques supplémentaires n'améliorent pas la précision ici : les 24 caractéristiques de base portent déjà l'information.",
         "الخصائص الإضافية لا تحسّن الدقة هنا: الخصائص الأساسية الـ 24 تحمل المعلومة أصلًا."),
    "The set '{}' gives {} versus {} for the basic features.": ("Le jeu « {} » donne {} contre {} pour les caractéristiques de base.", "تعطي المجموعة «{}» نسبة {} مقابل {} للخصائص الأساسية."),
    "A real improvement needs to hold on real data, not only on the emulator.": ("Une vraie amélioration doit se vérifier sur des données réelles, pas seulement sur l'émulateur.", "التحسّن الحقيقي يجب أن يصمد على بيانات حقيقية لا على المحاكي فقط."),
    "Best model per test:": ("Meilleur modèle par test :", "أفضل نموذج في كل اختبار:"),
    "If the winner changes from test to test, no model is clearly better and the stress tests matter more than the model.":
        ("Si le gagnant change d'un test à l'autre, aucun modèle n'est nettement meilleur et les tests de robustesse comptent plus que le modèle.",
         "إذا تغيّر الفائز من اختبار لآخر فلا يوجد نموذج أفضل بوضوح، وتكون اختبارات الإجهاد أهم من النموذج."),
}
