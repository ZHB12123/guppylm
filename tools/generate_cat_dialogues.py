"""Generate Chinese cat dialogue for GuppyLM via a Chat Completions compatible API.

每个类别留出最后一个场景做验证集。生成结果写入 data_cat/train.jsonl 与
data_cat/eval.jsonl（GuppyLM 训练格式），并保留 generation.sqlite3 以支持断点续跑。
默认并发请求多个场景，适合不限量的 API。

用法：
    LLM_API_KEY=... python tools/generate_cat_dialogues.py --train 30000 --eval 2000
"""
import argparse
import json
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

PROMPT = Path(__file__).with_name('prompts') / 'cat_dialogue_zh.txt'
DEFAULT_BASE_URL = 'https://macstudio.zzzhhhbbb.dpdns.org/v1'
DEFAULT_MODEL = 'Qwen4-35B-A3B-8bit'
TOKENIZER = Path('data') / 'tokenizer.json'
MAX_SEQ_LEN = 126  # 为 max_seq_len=128 留出余量
# 每个类别 6 个场景；训练集用前 5 个，验证集用最后一个，避免同一事件泄漏。
SCENES = {
    'food': (
        '主人打开装猫粮的桶', '晚饭刚吃过又在蹭碗', '主人把零食藏进抽屉',
        '罐头拉环刚被拉开', '主人蹲在冰箱前挑吃的', '猫粮碗被挪到了新位置',
    ),
    'water': (
        '水碗刚换过清水', '饮水机突然停了', '杯沿沾着水，猫凑过去闻',
        '主人打开水龙头洗手', '浴室地上有一滩水', '水碗里落进了一根毛',
    ),
    'touch': (
        '猫主动把脑袋凑到手边', '主人摸肚子时猫躲开', '梳毛梳到了一处小结',
        '主人想抱起正在睡觉的猫', '主人擦猫的爪子', '主人把手停在猫背上没有动',
    ),
    'noise': (
        '门铃忽然响了', '吸尘器刚刚关掉', '隔壁拖椅子，猫竖起耳朵',
        '楼上掉了个重东西', '外面放起了鞭炮', '吹风机在柜子里被翻出来',
    ),
    'sleep': (
        '太阳晒到了猫窝', '主人起身挪动了猫的枕头', '夜里主人发现猫占着拖鞋',
        '猫在纸箱里睡得正沉', '主人半夜去洗手间', '闹钟响之前猫先醒了',
    ),
    'play': (
        '逗猫棒停在半空', '小球滚到沙发底下', '纸团落在猫爪边',
        '激光笔的红点停在墙上', '主人把猫抓板翻了个面', '猫自己叼着玩具来找人',
    ),
    'company': (
        '主人刚回家蹲下打招呼', '主人叹气，身边留着空位', '主人谢谢猫陪自己加班',
        '主人准备出门换鞋', '主人在浴室里关着门', '主人出差几天刚拖着箱子进门',
    ),
    'space': (
        '纸箱刚拆空', '主人把卧室门关上了', '窗台上的垫子被挪开了',
        '柜子顶上放了个新篮子', '床底下的灰尘被扫出来了', '阳台的门开了一条缝',
    ),
    'smell': (
        '主人手上有陌生猫的味道', '毯子洗过换了味道', '主人带回来的袋子沾着青草味',
        '门口有陌生的鞋', '沙发上有别的动物的味道', '空气里有淡淡的橘子皮味',
    ),
    'human': (
        '主人问猫懂不懂周一', '主人对着电脑开会', '主人问猫知不知道房租涨了',
        '主人盯着手机不说话', '主人把脸埋进猫的毛里', '主人说今天不想动',
    ),
    'litter': (
        '猫砂盆刚换过新砂', '盆里有一处没埋好', '主人拿着铲子走过来',
        '猫在盆边转了两圈', '猫砂带到了地板上', '主人把猫砂盆挪了地方',
    ),
    'window': (
        '窗外落了一只鸟', '外面开始下雨', '风把窗帘吹起来',
        '楼下有人走过', '玻璃上蒙了一层雾', '雪落在窗台上',
    ),
    'weather': (
        '屋里突然变冷了', '今天格外闷热', '空气潮得毛都塌了',
        '阳光照得地板发烫', '起风了，窗框在响', '外面天一下子暗了',
    ),
    'carrier': (
        '航空箱被从柜子顶拿下来', '箱子放在门口没关', '车刚发动',
        '主人把猫放进箱子里', '从外面回到家，箱子刚打开', '箱子里面垫了新毛巾',
    ),
    'vet': (
        '医生把听诊器贴过来', '针头刚被拿出来', '主人在喂一颗药',
        '猫被放上秤', '医生翻开猫的耳朵', '诊室里有别的动物的叫声',
    ),
    'health': (
        '猫打了个喷嚏', '猫干呕出一团毛球', '猫一直挠耳朵',
        '猫的眼睛有点湿', '猫走路时抬着一只脚', '猫的鼻子干干的',
    ),
    'othercat': (
        '窗外有只猫在盯着看', '家里来了一只陌生的猫', '镜子里的猫也看着这边',
        '主人身上有别的猫的毛', '楼下传来猫打架的声音', '门口有猫留下的气味',
    ),
    'dog': (
        '外面有狗在叫', '主人带回来一身狗味', '狗从门口经过',
        '主人在看狗的视频', '隔壁新养了一只小狗', '狗叫声越来越近',
    ),
    'scratching': (
        '猫在沙发上磨爪子', '主人把猫抓板放平了', '桌腿被挠出了印子',
        '主人新买了一块地毯', '猫在门框边伸爪子', '主人握住猫的前爪',
    ),
    'climbing': (
        '猫跳上了书架', '猫爬到了冰箱顶上', '主人在衣柜里找东西',
        '猫钻进了桌子底下', '猫爬架新换了一层', '猫在窗帘后面露出尾巴',
    ),
    'boxbag': (
        '快递箱放在客厅中间', '塑料袋被风吹得响', '主人的背包拉链开着',
        '购物袋放在地上', '行李箱摊开在床上', '收纳盒的盖子没盖',
    ),
    'sunlight': (
        '地板上有一块光斑', '阳光移到了猫的爪子上', '主人在晒被子',
        '窗台的影子变长了', '太阳快落山了', '光从门缝里漏进来',
    ),
    'night': (
        '半夜猫在客厅跑了一圈', '猫在主人枕边叫', '月光照在地板上',
        '门外有脚步声', '天刚亮，鸟开始叫', '夜里冰箱突然响了一下',
    ),
    'owner_mood': (
        '主人回家后一直没说话', '主人生气地放下包', '主人眼睛红红的',
        '主人难得笑出声', '主人在屋里来回走', '主人躺在床上不动',
    ),
    'routine': (
        '到了平时喂饭的时间', '主人拿起铲子', '主人回家刚换下鞋',
        '主人关掉了客厅的灯', '闹钟响了', '主人拿起钥匙',
    ),
    'kitchen': (
        '主人在切菜', '罐头被打开了', '锅里在煎鱼',
        '冰箱门开着', '主人在洗碗', '烤箱发出提示音',
    ),
    'door': (
        '大门开了', '主人把门关紧', '有人敲门',
        '电梯在门口停下', '门缝里透进光', '主人虚掩着门',
    ),
    'clothing': (
        '主人穿上毛衣', '袜子被猫叼走了', '主人在找围巾',
        '帽子放在椅子上', '主人的鞋带松着', '洗好的衣服堆在床上',
    ),
    'neighbor': (
        '隔壁在拖椅子', '楼上在装修', '门外有脚步声经过',
        '隔壁电视声很大', '远处传来音乐', '隔壁在吵架',
    ),
    'holiday': (
        '外面在放烟花', '家里来了客人', '主人挂起了装饰',
        '桌上放着一个礼物盒', '主人在准备年夜饭', '客厅里多了一个旅行箱',
    ),
    'phone': (
        '主人的手机响了', '主人在视频通话', '主人举着手机对着猫',
        '充电线垂在沙发边', '平板上放着鸟的视频', '手机掉在地板上',
    ),
    'cleaning': (
        '主人在拖地', '吸尘器在客厅响', '主人喷了清洁剂',
        '抹布停在猫旁边', '主人在换床单', '垃圾袋被系上了',
    ),
    'insects': (
        '一只飞虫撞在灯上', '蚊子从耳边飞过', '苍蝇落在窗玻璃上',
        '蜘蛛从墙角爬过', '蚂蚁排成一条线', '一只飞蛾贴在纱窗上',
    ),
    'mirror': (
        '猫在镜子里看见自己', '玻璃门映出猫的影子', '主人把镜子擦亮了',
        '猫对着倒影抬爪子', '车窗里有一只猫', '水面上有猫的影子',
    ),
    'names': (
        '主人叫猫的名字', '主人连着叫了好几声', '主人用外号喊猫',
        '主人吹了声口哨', '主人小声叫猫过来', '主人叫错成了别的名字',
    ),
    'commands': (
        '主人说过来', '主人让猫坐下', '主人说不行',
        '主人让猫等一下', '主人拍了拍床边', '主人指着猫抓板',
    ),
    'hunger': (
        '猫在饭碗边等着', '猫半夜去舔空碗', '主人换了新牌子的粮',
        '猫闻了闻就走开', '猫肚子叫了一声', '猫盯着主人手里的碗',
    ),
    'treats': (
        '零食袋发出响声', '主人拿出冻干', '猫条被撕开一角',
        '主人把药藏进食物', '主人奖励了一块零食', '猫在零食柜前坐下',
    ),
    'greeting': (
        '主人刚进门说你好', '主人早上醒来跟猫打招呼', '主人蹲下来对猫说嗨',
        '主人伸手摸了摸猫的头', '主人用手指碰了碰猫的耳朵',
        '主人没有出声，只是伸手摸了摸猫的背',
    ),
}

SPECIAL_INPUTS = (
    ('空输入', ''),
    ('问号', '？'),
    ('省略号', '……'),
    ('感叹号', '！'),
    ('句号', '。'),
    ('连续问号', '？？？'),
    ('混合符号', '……！？'),
    ('英文问号', '?'),
    ('英文连续问号', '???'),
    ('英文感叹号', '!'),
    ('英文省略号', '...'),
    ('数字串', '123'),
    ('符号串', '@#$%'),
)


CATEGORY_HINTS = {
    'greeting': '人的话只写简短招呼（你好/嗨/早上好）或一句单纯描述动作的话，不要引入其他话题；猫只回应这次招呼或触碰。',
}
SILENT_TOUCH_HINT = '人的话不能是招呼或聊天，只能是一句极简的动作描述，例如“我伸手摸了摸你的背”，不要带引号或括号；猫只回应这次触碰。'


def scene_hint(category, scene):
    if category != 'greeting':
        return ''
    if '没有出声' in scene or '没有说话' in scene:
        return SILENT_TOUCH_HINT
    return CATEGORY_HINTS['greeting']


ANGLES = (
    '这次让人随口说，猫不一定马上照做。',
    '这次让人的话更短，有的只说半句。',
    '这次多写猫先有动作再接话的感觉，但只保留对话。',
    '这次让猫有点迟疑，回答慢半拍。',
    '这次让猫直接说出想要或不想要。',
    '这次让人的语气更疲惫或更温和。',
    '这次让猫误会人的意思，人就着误会再问。',
    '这次写一件很小的事，不要讲成道理。',
    '这次让人的邀请和猫的拒绝同时出现。',
    '这次让猫的关注点落在气味或声音的细节上。',
    '这次让对话发生在人刚做完别的事之后。',
    '这次少用感叹，把情绪压在平常话里。',
)

BAD_TEXT = re.compile(r'铲屎官|语言模型|人工智能|作为一只猫|<\|')


class ApiError(RuntimeError):
    pass


class FatalApiError(ApiError):
    pass


def request_messages(system, scene, count, prior, angle, hint='', fixed_user=None):
    if fixed_user is not None:
        shown = '空字符串' if fixed_user == '' else f'“{fixed_user}”'
        instruction = (f'本批事件：{scene}。写 {count} 对独立对话。user 字段必须原样写成{shown}，'
                       f'不要添加任何其他字；assistant 写猫对这次无声招呼或触碰的回应。'
                       f'{hint}{angle}让猫的回应有直接和含蓄的变化，接住眼前这件事。'
                       '只用简体中文，不要出现英文单词、括号或旁白。')
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': instruction}]
    instruction = f'本批事件：{scene}。写 {count} 对独立对话。{hint}{angle}让人的表达有直接和含蓄的变化，猫的回复要接住眼前这件事，并符合事件发生的先后。只用简体中文，不要出现英文单词、括号或旁白。'
    if prior:
        shown = prior[-10:]
        rest = prior[:-10]
        if rest:
            shown += random.sample(rest, min(10, len(rest)))
            random.shuffle(shown)
        instruction += '\n本事件已用过的部分问法，请换个角度，不要只替换语气词或标点：' + json.dumps(shown, ensure_ascii=False)
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': instruction}]


def parse_items(content):
    text = content.strip()
    if text.startswith('```'):
        text = re.sub(r'^```[A-Za-z]*\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    start = text.find('{')
    if start < 0:
        raise ValueError('响应中没有 JSON 对象')
    payload, _ = json.JSONDecoder().raw_decode(text, start)
    items = payload['dialogues']
    if not isinstance(items, list):
        raise ValueError('dialogues 应为数组')
    return items


def fetch(url, key, model, messages):
    body = json.dumps({
        'model': model,
        'messages': messages,
        'temperature': 0.9,
        'top_p': 0.95,
        'max_tokens': 4096,
        'chat_template_kwargs': {'enable_thinking': False},
    }, ensure_ascii=False).encode()
    command = [
        'curl', '-sS', '--http2', '--max-time', '180',
        '-H', 'Authorization: Bearer ' + key,
        '-H', 'Content-Type: application/json',
        '--data-binary', '@-', url,
        '-w', '\n__STATUS__%{http_code}',
    ]
    last = None
    for attempt in range(5):
        try:
            result = subprocess.run(command, input=body, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=200)
            if result.returncode != 0:
                last = ApiError(result.stderr.decode(errors='replace').strip()[:200])
            else:
                payload, status = result.stdout.rsplit(b'\n__STATUS__', 1)
                status = int(status)
                if status in (400, 401, 403, 404):
                    raise FatalApiError(f'API 返回 HTTP {status}，请检查地址、模型、额度及密钥。')
                if status != 200:
                    last = ApiError(f'HTTP {status}')
                else:
                    envelope = json.loads(payload)
                    content = envelope['choices'][0]['message'].get('content') or ''
                    if not content.strip():
                        raise ValueError('content 为空')
                    return parse_items(content)
        except FatalApiError:
            raise
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as exc:
            last = exc
        time.sleep(min(2 ** (attempt + 1), 20))
    raise ApiError(f'重试后仍失败：{last!r}')


def clean(value, limit):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if (not re.search(r'[\u3400-\u9fff]', text) or len(text) > limit or
            re.search(r'[\r\n]|<\||<pad>|[A-Za-z（）()<>#$@/\\^~`]|^(?:主人|用户|助手|猫咪|小猫|猫)[：:]', text) or
            BAD_TEXT.search(text)):
        return None
    return text


def fingerprint(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def make_text(q, a):
    return f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>'


def load_tokenizer(path=None):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    path = Path(path) if path is not None else TOKENIZER
    if not path.exists():
        return None
    return Tokenizer.from_file(str(path))


def valid_pair(item, tokenizer, fixed_user=None):
    if not isinstance(item, dict):
        return None
    a = clean(item.get('assistant'), 75)
    if not a:
        return None
    q = fixed_user if fixed_user is not None else clean(item.get('user'), 50)
    if (fixed_user is None and not q) or len(q) + len(a) > 115:
        return None
    if tokenizer is not None and len(tokenizer.encode(make_text(q, a)).ids) > MAX_SEQ_LEN:
        return None
    return q, a


def run_scene(system, category, scene, split, quota, args, url, key, db, lock, tokenizer, fixed_user=None):
    with lock:
        prior = [r[0] for r in db.execute('SELECT q FROM pairs WHERE split=? AND scene=? ORDER BY rowid', (split, scene))]
    stalls = failures = 0
    while len(prior) < quota:
        count = min(args.batch_size, quota - len(prior))
        messages = request_messages(system, scene, count, prior if fixed_user is None else [],
                                    random.choice(ANGLES), scene_hint(category, scene), fixed_user)
        try:
            items = fetch(url, key, args.model, messages)
        except FatalApiError:
            raise
        except ApiError as exc:
            print(f'警告 | {split} | {scene} | {exc}', flush=True)
            failures += 1
            if failures >= 8:
                print(f'跳过 | {split} | {scene} | 连续请求失败，已保存进度', flush=True)
                return
            time.sleep(10)
            continue
        added = 0
        with lock:
            for item in items:
                pair = valid_pair(item, tokenizer, fixed_user)
                if pair is None:
                    continue
                q, a = pair
                signature = fingerprint(q) if fixed_user is None else f'special:{split}:{scene}:{fingerprint(a)}'
                if db.execute(
                    'INSERT OR IGNORE INTO pairs VALUES (?,?,?,?,?,?)',
                    (signature, split, category, scene, q, a),
                ).rowcount:
                    prior.append(q)
                    added += 1
                if added >= count:
                    break
            db.commit()
        print(f'{split} | {scene} | {len(prior)}/{quota}', flush=True)
        stalls = stalls + 1 if added == 0 else 0
        failures = 0
        if stalls >= 4:
            print(f'跳过 | {split} | {scene} | 连续没有新增，已保存进度', flush=True)
            return


def export_files(db, directory):
    for split in ('train', 'eval'):
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=directory, delete=False) as f:
            for category, scene, q, a in db.execute('SELECT category, scene, q, a FROM pairs WHERE split=? ORDER BY rowid', (split,)):
                f.write(json.dumps(dict(text=make_text(q, a), category=category, scene=scene), ensure_ascii=False) + '\n')
        os.replace(f.name, directory / (split + '.jsonl'))


def print_stats(db):
    for split in ('train', 'eval'):
        rows = list(db.execute('SELECT category, scene, q, a FROM pairs WHERE split=?', (split,)))
        if not rows:
            print(f'{split}: 0 条')
            continue
        ql = sorted(len(r[2]) for r in rows)
        al = sorted(len(r[3]) for r in rows)
        print(f'{split}: {len(rows)} 条，{len({r[1] for r in rows})} 个场景，'
              f'问句中位 {ql[len(ql) // 2]} 字，回答中位 {al[len(al) // 2]} 字，'
              f'最长问句 {ql[-1]} 字，最长回答 {al[-1]} 字')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=os.getenv('LLM_MODEL', DEFAULT_MODEL))
    p.add_argument('--base-url', default=os.getenv('LLM_BASE_URL', DEFAULT_BASE_URL))
    p.add_argument('--api-key', default=os.getenv('LLM_API_KEY'))
    p.add_argument('--output-dir', type=Path, default=Path('data_cat'))
    p.add_argument('--train', type=int, default=100, help='训练集累计目标条数')
    p.add_argument('--eval', type=int, default=20, help='验证集累计目标条数')
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--checkpoint', type=int, default=900, help='每隔多少秒导出一次 jsonl，0 表示只在结束时导出')
    p.add_argument('--tokenizer', type=Path, help='用于长度校验的 tokenizer，默认使用输出目录或 data/tokenizer.json')
    p.add_argument('--special-train-per-input', type=int, default=0, help='空输入/纯标点每种输入的训练条数')
    p.add_argument('--special-eval-per-input', type=int, default=0, help='空输入/纯标点每种输入的验证条数')
    p.add_argument('--preview', action='store_true', help='只展示一个批次的提示词')
    args = p.parse_args()
    if min(args.train, args.eval, args.special_train_per_input, args.special_eval_per_input) < 0 or not 1 <= args.batch_size <= 20 or not 1 <= args.workers <= 16:
        p.error('样本数须非负，batch-size 须在 1 到 20 之间，workers 须在 1 到 16 之间')
    system = PROMPT.read_text(encoding='utf-8')
    if args.preview:
        print(json.dumps(request_messages(system, SCENES['food'][0], args.batch_size, [], ANGLES[0]), ensure_ascii=False, indent=2))
        return
    if not all((args.api_key, args.base_url, args.model)):
        p.error('需要 API key（--api-key 或 LLM_API_KEY），以及 --base-url、--model')
    url = args.base_url.rstrip('/') + '/chat/completions'
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / 'generation.sqlite3'
    if not cache.exists() and any((directory / name).exists() for name in ('train.jsonl', 'eval.jsonl')):
        p.error('目录已有其他数据，请指定新的 --output-dir')
    db = sqlite3.connect(cache, check_same_thread=False)
    db.execute('CREATE TABLE IF NOT EXISTS pairs (signature TEXT PRIMARY KEY, split TEXT, category TEXT, scene TEXT, q TEXT, a TEXT)')
    lock = threading.Lock()
    tokenizer_path = args.tokenizer
    if tokenizer_path is None:
        tokenizer_path = directory / 'tokenizer.json'
        if not tokenizer_path.exists():
            tokenizer_path = TOKENIZER
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer is None:
        print('提示：未加载 tokenizer，将用字符长度代替 128 token 限制', flush=True)
    else:
        print(f'长度校验 tokenizer：{tokenizer_path}', flush=True)
    if args.checkpoint > 0:
        def checkpoint_loop():
            while True:
                time.sleep(args.checkpoint)
                with lock:
                    export_files(db, directory)
        threading.Thread(target=checkpoint_loop, daemon=True).start()
    jobs = []
    for split, target in [('train', args.train), ('eval', args.eval)]:
        events = [(k, s) for k, scenes in SCENES.items() for s in (scenes[:-1] if split == 'train' else scenes[-1:])]
        for i, (category, scene) in enumerate(events):
            quota = target // len(events) + int(i < target % len(events))
            if quota > 0:
                jobs.append((category, scene, split, quota, None))
    for label, fixed in SPECIAL_INPUTS:
        if args.special_train_per_input > 0:
            jobs.append(('greeting', f'特殊输入：{label}', 'train', args.special_train_per_input, fixed))
        if args.special_eval_per_input > 0:
            jobs.append(('greeting', f'特殊输入（验证）：{label}', 'eval', args.special_eval_per_input, fixed))
    try:
        with ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(jobs)))) as pool:
            futures = [pool.submit(run_scene, system, c, s, sp, quota, args, url, args.api_key, db, lock, tokenizer, fixed)
                       for c, s, sp, quota, fixed in jobs]
            for future in futures:
                future.result()
    finally:
        with lock:
            export_files(db, directory)
            print_stats(db)
        db.close()
    if TOKENIZER.exists() and not (directory / 'tokenizer.json').exists():
        shutil.copyfile(TOKENIZER, directory / 'tokenizer.json')
    print(f'已写入 {directory}（train.jsonl / eval.jsonl / tokenizer.json）', flush=True)


if __name__ == '__main__':
    try:
        main()
    except ApiError as exc:
        sys.exit(str(exc))
    except (ValueError, KeyError, IndexError, AttributeError, TypeError) as exc:
        sys.exit(f'响应格式不符合预期，请检查模型是否支持按提示输出 JSON：{exc}')
