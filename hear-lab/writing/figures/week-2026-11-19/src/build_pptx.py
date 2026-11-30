import os, zipfile, io
from PIL import Image, ImageChops
T = os.environ["TILES"]; OUTP = os.environ["OUTP"]; TMP = os.environ["TMP_MEDIA"]; os.makedirs(TMP, exist_ok=True)
EMU = 914400; SW, SH = 12192000, 6858000; PAD = int(0.2 * EMU); TOP = int(1.0 * EMU)
def trimmed(n):
    im = Image.open(os.path.join(T, n)).convert("RGB")
    bb = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    if bb:
        p = 24; im = im.crop((max(bb[0]-p,0), max(bb[1]-p,0), min(bb[2]+p,im.width), min(bb[3]+p,im.height)))
    out = os.path.join(TMP, n); im.save(out); return out, im.size
S = [("Where we are", ["00_where.png"], "stack"), ("What is already known, and what is new", ["01_gap.png"], "stack"), ("Question 1: how much does direction add, and when?", ["01_question1.png"], "stack"), ("Question 2: add an encoder comparison", ["02_question2.png"], "stack"), ("Where I need your view", ["03_pi.png"], "stack"), ("The simulator gap", ["04_gap.png"], "stack"), ("Budget and plan", ["05_budget.png"], "stack"), ("Decisions for today", ["06_decisions.png"], "stack")]
def cells(layout, n):
    aw, ah = SW - 2*PAD, SH - TOP - PAD
    if layout == "stack":
        h = (ah - PAD*(n-1)) // n; return [(PAD, TOP + i*(h+PAD), aw, h) for i in range(n)]
    if layout == "L":
        lw = int(aw*0.5); rw = aw - lw - PAD; h2 = (ah-PAD)//2
        return [(PAD, TOP, lw, ah), (PAD+lw+PAD, TOP, rw, h2), (PAD+lw+PAD, TOP+h2+PAD, rw, h2)]
    th = int(ah*0.5); bh = ah-th-PAD; bw = (aw-PAD)//2
    return [(PAD, TOP, aw, th), (PAD, TOP+th+PAD, bw, bh), (PAD+bw+PAD, TOP+th+PAD, bw, bh)]
def esc(s): return s.replace("&","&amp;").replace("<","&lt;")
NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
def slide_xml(title, pics):
    sp = ['<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="%d" y="%d"/><a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr wrap="square" anchor="ctr"/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="3200" b="1"><a:solidFill><a:srgbClr val="1A1A1A"/></a:solidFill></a:rPr><a:t>%s</a:t></a:r></a:p></p:txBody></p:sp>' % (PAD, int(0.15*EMU), SW-2*PAD, int(0.8*EMU), esc(title))]
    for i, (rid, x, y, w, h, nm) in enumerate(pics):
        sp.append('<p:pic><p:nvPicPr><p:cNvPr id="%d" name="%s" descr="%s"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm><a:off x="%d" y="%d"/><a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>' % (10+i, esc(nm), esc(nm), rid, x, y, w, h))
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sld %s><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>%s</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>' % (NS, "".join(sp))
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
def rels(items): return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">%s</Relationships>' % "".join('<Relationship Id="%s" Type="%s/%s" Target="%s"/>' % (i, REL, t, tg) for i, t, tg in items)
THEME = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Plain"><a:themeElements><a:clrScheme name="Plain"><a:dk1><a:srgbClr val="1A1A1A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="333333"/></a:dk2><a:lt2><a:srgbClr val="EEEEEE"/></a:lt2><a:accent1><a:srgbClr val="1F5FA8"/></a:accent1><a:accent2><a:srgbClr val="D9480F"/></a:accent2><a:accent3><a:srgbClr val="2A8A4A"/></a:accent3><a:accent4><a:srgbClr val="6FA3D8"/></a:accent4><a:accent5><a:srgbClr val="555555"/></a:accent5><a:accent6><a:srgbClr val="999999"/></a:accent6><a:hlink><a:srgbClr val="1F5FA8"/></a:hlink><a:folHlink><a:srgbClr val="555555"/></a:folHlink></a:clrScheme><a:fontScheme name="Plain"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="Plain"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="28575"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'
MASTER = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldMaster %s><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>' % NS
LAYOUT = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldLayout %s type="blank" preserve="1"><p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>' % NS
n = len(S)
PRES = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation %s><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>%s</p:sldIdLst><p:sldSz cx="%d" cy="%d"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>' % (NS, "".join('<p:sldId id="%d" r:id="rId%d"/>' % (256+i, 2+i) for i in range(n)), SW, SH)
CT = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>%s</Types>' % "".join('<Override PartName="/ppt/slides/slide%d.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' % (i+1) for i in range(n))
with zipfile.ZipFile(OUTP, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", CT)
    z.writestr("_rels/.rels", rels([("rId1", "officeDocument", "ppt/presentation.xml")]))
    z.writestr("ppt/presentation.xml", PRES)
    z.writestr("ppt/_rels/presentation.xml.rels", rels([("rId1", "slideMaster", "slideMasters/slideMaster1.xml")] + [("rId%d" % (2+i), "slide", "slides/slide%d.xml" % (i+1)) for i in range(n)]))
    z.writestr("ppt/slideMasters/slideMaster1.xml", MASTER)
    z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels([("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", "theme", "../theme/theme1.xml")]))
    z.writestr("ppt/slideLayouts/slideLayout1.xml", LAYOUT)
    z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels([("rId1", "slideMaster", "../slideMasters/slideMaster1.xml")]))
    z.writestr("ppt/theme/theme1.xml", THEME)
    for si, (title, names, layout) in enumerate(S, 1):
        pics = []; rl = [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")]
        for k, (nm, (cx, cy, cw, ch)) in enumerate(zip(names, cells(layout, len(names)))):
            path, (iw, ih) = trimmed(nm); r = min(cw/iw, ch/ih); w, h = int(iw*r), int(ih*r)
            mname = "s%d_%d_%s" % (si, k, nm); z.write(path, "ppt/media/" + mname)
            rid = "rId%d" % (2+k); rl.append((rid, "image", "../media/" + mname))
            pics.append((rid, cx + (cw-w)//2, cy + (ch-h)//2, w, h, nm.replace(".png","").replace("_"," ")))
        z.writestr("ppt/slides/slide%d.xml" % si, slide_xml("%d. %s" % (si, title), pics))
        z.writestr("ppt/slides/_rels/slide%d.xml.rels" % si, rels(rl))
print("wrote", OUTP)
