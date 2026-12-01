"""Save the exact GPT crops and a one-image visual summary for a web run."""

import base64

from PIL import Image, ImageDraw, ImageFont, ImageOps

INK = '#14263d'
MUTED = '#526378'
PAPER = '#ffffff'
BACKGROUND = '#eff3f8'
BORDER = '#d8e1eb'
CITED = '#00745f'
TEAL_WASH = '#e2f4ee'


def font(size, bold=False):
    names = [
        'C:/Windows/Fonts/' + ('segoeuib.ttf' if bold else 'segoeui.ttf'),
        '/usr/share/fonts/truetype/dejavu/' + ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'),
        'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def lines(draw, text, width, face):
    """Wrap on whitespace, splitting long tokens if needed."""
    result, line = [], ''
    for word in text.split():
        attempt = f'{line} {word}' if line else word
        if draw.textlength(attempt, font=face) <= width:
            line = attempt
            continue
        if line:
            result.append(line)
        line = ''
        for char in word:
            if line and draw.textlength(line + char, font=face) > width:
                result.append(line)
                line = ''
            line += char
    if line:
        result.append(line)
    return result


def save_crops(folder, request, patches):
    items = [item for item in request['input'][0]['content'] if item['type'] == 'input_image']
    for item, patch in zip(items, patches, strict=True):
        image = base64.b64decode(item['image_url'].split(',', 1)[1], validate=True)
        (folder / (patch['id'] + '.jpg')).write_bytes(image)


def annotate_overview(image, dimensions, patches, cited):
    overview = image.convert('RGB')
    draw = ImageDraw.Draw(overview)
    width, height = overview.size
    full_width, full_height = dimensions
    label_font = font(13, True)
    for patch in sorted(patches, key=lambda patch: patch['id'] in cited):
        x = patch['level0_x'] * width / full_width
        y = patch['level0_y'] * height / full_height
        dx = patch['level0_size'] * width / full_width
        dy = patch['level0_size'] * height / full_height
        color = CITED if patch['id'] in cited else INK
        draw.rectangle((x, y, x + dx, y + dy), outline=color, width=2)
        bx = min(max(x + dx / 2, 13), width - 13)
        by = min(max(y + dy / 2, 12), height - 12)
        draw.rounded_rectangle((bx - 12, by - 10, bx + 12, by + 10), radius=5,
                               fill=color, outline=PAPER, width=1)
        draw.text((bx, by), patch['id'], font=label_font, fill=PAPER, anchor='mm')
    return overview


def save_summary(folder, result):
    width, pad, gap = 1480, 44, 16
    usable = width - pad * 2
    card_width = (usable - gap * 3) // 4
    image_side = card_width - 24
    heading, subtitle, body, small = font(37, True), font(23, True), font(20), font(16)
    measure = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    question = lines(measure, result['question'], usable, body)
    overview_width = 435
    info_width = usable - overview_width - 2 * gap
    cues = [lines(measure, f'{i}. {cue}', info_width - 34, small)
            for i, cue in enumerate(result['cues'], start=1)]
    status = {'OFFLINE_VERIFIED': 'Offline preview', 'OK': result.get('answer', '')}.get(result['status'], result['status'])
    explanation = result.get('explanation') or result.get('error') or 'Local crops prepared for GPT.'
    reason = lines(measure, explanation, info_width - 34, body)
    info_height = max(300, 139 + 26 * len(reason) + 23 * sum(map(len, cues)))
    first_y = 125 + 28 * len(question)
    grid_y = first_y + info_height + 62
    rows = (len(result['patches']) + 3) // 4
    card_height = image_side + 90
    height = grid_y + rows * (card_height + gap) + 35
    image = Image.new('RGB', (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)

    draw.text((pad, 34), 'Whole-slide review', font=heading, fill=INK)
    draw.text((pad, 83), result['file_name'], font=small, fill=MUTED)
    for i, line in enumerate(question):
        draw.text((pad, 112 + i * 28), line, font=body, fill=INK)

    draw.rounded_rectangle((pad, first_y, pad + overview_width, first_y + info_height), radius=18, fill=PAPER)
    draw.text((pad + 16, first_y + 14), 'Slide overview', font=subtitle, fill=INK)
    with Image.open(folder / 'overview.jpg') as original:
        overview = ImageOps.contain(original, (overview_width - 32, info_height - 68))
        image.paste(overview, (pad + (overview_width - overview.width) // 2,
                              first_y + 55 + (info_height - 68 - overview.height) // 2))

    right = pad + overview_width + gap
    draw.rounded_rectangle((right, first_y, width - pad, first_y + info_height), radius=18, fill=PAPER)
    x, y = right + 17, first_y + 14
    draw.text((x, y), f'GPT result  /  {status}', font=subtitle, fill=INK)
    y += 40
    for line in reason:
        draw.text((x, y), line, font=body, fill=INK)
        y += 26
    cited = result.get('patch_ids', [])
    if result['status'] == 'OK' and cited:
        draw.text((x, y + 5), 'GPT citations: ' + ', '.join(cited), font=small, fill=CITED)
        y += 27
    draw.text((x, y + 12), 'MedPsy search cues', font=subtitle, fill=INK)
    y += 49
    for cue in cues:
        for line in cue:
            draw.text((x, y), line, font=small, fill=MUTED)
            y += 23

    draw.text((pad, grid_y - 40), 'Selected crops', font=subtitle, fill=INK)
    for i, patch in enumerate(result['patches']):
        x = pad + (i % 4) * (card_width + gap)
        y = grid_y + (i // 4) * (card_height + gap)
        is_cited = patch['id'] in cited
        draw.rounded_rectangle((x, y, x + card_width, y + card_height), radius=14,
                               fill=TEAL_WASH if is_cited else PAPER, outline=CITED if is_cited else BORDER,
                               width=3 if is_cited else 1)
        label = patch['id'] + ('   Cited by GPT' if is_cited else '')
        draw.text((x + 12, y + 10), label, font=small, fill=CITED if is_cited else INK)
        with Image.open(folder / (patch['id'] + '.jpg')) as crop:
            image.paste(crop.resize((image_side, image_side), Image.Resampling.LANCZOS), (x + 12, y + 38))
        cue_lines = lines(measure, patch['cue'], image_side, small)
        for j, line in enumerate(cue_lines[:2]):
            if j == 1 and len(cue_lines) > 2:
                while draw.textlength(line + '…', font=small) > image_side:
                    line = line[:-1]
                line += '…'
            draw.text((x + 12, y + 46 + image_side + j * 19), line, font=small, fill=MUTED)
    image.save(folder / 'summary.png')
