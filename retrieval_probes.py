"""Fabricated parallel claims. First two statements per row address the precise claim."""
CASES = """
The patient currently has a fever.|There is no fever today.|Temperature is normal at present.|Call if a fever develops.|A relative reported fever.|Fever resolved last year.
患者目前发烧。|今天没有发热。|目前体温正常。|如果发热请联系医生。|家人出现了发热。|去年的发烧已经好了。
The left foot is swollen.|Swelling affects the left foot.|There is edema of the left foot.|The right foot is swollen.|The left hand is swollen.|There is pain in the left foot.
患者左脚肿胀。|左脚出现肿胀。|左足有水肿。|患者右脚肿胀。|患者左手肿胀。|左脚疼痛。
The wound is bleeding now.|The bleeding has stopped.|No blood is coming from the wound.|The wound bled yesterday.|Watch for bleeding from the wound.|There is drainage from the wound.
伤口现在正在出血。|出血已经停止。|伤口没有流血。|伤口昨天出血了。|注意伤口是否出血。|伤口有渗液。
The pain is getting worse.|Pain has been increasing.|Discomfort is becoming more severe.|Pain is present in the hand.|The rash is getting worse.|Seek help if the pain gets worse.
疼痛越来越严重。|疼痛正在加重。|不适感逐渐加剧。|手部有疼痛。|皮疹越来越严重。|如果疼痛加重请就医。
The rash started yesterday.|The rash began a month ago.|The eruption first appeared several weeks ago.|The rash was examined yesterday.|Itching started yesterday.|The rash worsened yesterday.
皮疹昨天才出现。|皮疹一个月前就开始了。|数周前首次出现皮疹。|昨天检查了皮疹。|瘙痒昨天才出现。|皮疹昨天加重。
There is pus in the wound.|The wound is producing purulent discharge.|Pus is visible in the wound bed.|If pus appears, seek care.|The wound has no odor.|The nearby blister contains pus.
伤口有脓液。|伤口出现脓性分泌物。|创面可见脓液。|若有脓液请就诊。|伤口没有异味。|旁边的水疱里有脓液。
A skin biopsy was already performed.|No skin sample has been taken yet.|A biopsy has not been done.|A skin biopsy may be needed.|They discussed the skin biopsy.|A blood test was performed.
已经做了皮肤活检。|目前还没有取皮肤样本。|尚未做活检。|可能需要皮肤活检。|讨论了皮肤活检。|已经做了血液检查。
The itching is limited to the scalp.|Only the scalp itches.|The itch affects the scalp alone.|The scalp is red.|Itching occurs at night.|The rash is limited to the scalp.
只有头皮发痒。|瘙痒仅限于头皮。|只有头部皮肤有痒感。|头皮发红。|夜间出现瘙痒。|皮疹仅限于头皮。
The rash spread to the trunk.|The rash remains confined to the hands.|There are no lesions on the trunk.|The rash spread to the arms.|Check whether it spreads to the trunk.|The trunk is painful.
皮疹扩散到躯干。|皮疹仍然只在双手。|躯干没有皮损。|皮疹扩散到手臂。|观察是否蔓延到躯干。|躯干疼痛。
The patient takes an oral antibiotic.|The patient is taking antibiotics by mouth.|Antibiotic tablets are in use.|An oral antibiotic was considered.|Antibiotic cream was prescribed.|The patient takes an oral antihistamine.
患者正在口服抗生素。|患者正在服用抗菌药片。|目前通过口服方式使用抗生素。|曾考虑口服抗生素。|开了抗生素软膏。|患者正在口服抗过敏药。
The child has a history of eczema.|The child has never had eczema.|There is no prior dermatitis in this child.|The parent has a history of eczema.|The child has a history of asthma.|Eczema is under consideration.
孩子过去得过湿疹。|孩子从未得过湿疹。|这名儿童以往没有皮炎。|家长过去得过湿疹。|孩子过去得过哮喘。|正在考虑湿疹的可能性。
The redness is fading.|The redness is less intense.|The red color is gradually subsiding.|The swelling is fading.|The redness is on the knee.|Check whether the redness fades.
红斑正在消退。|红斑颜色变浅了。|发红的情况在逐渐减轻。|肿胀正在消退。|红斑位于膝盖。|观察红斑是否消退。
""".strip().splitlines()
