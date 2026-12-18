"""Pillow-drawn demo: held-out predictions + confusion matrix. No matplotlib."""
import os
from PIL import Image, ImageDraw, ImageFont
def _font(s=15):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default()
SHORT={"ai_food_character_scene":"AI food scene","marine_ai_scene":"marine scene","photographic_food_closeup":"food closeup"}
def contact_sheet(paths,true,pred,conf,labels,out,cols=6):
    cell,lab=190,44; rows=(len(paths)+cols-1)//cols
    im=Image.new("RGB",(cols*cell,rows*(cell+lab)+54),(13,20,32)); d=ImageDraw.Draw(im)
    d.text((14,12),"Coastal Vision - held-out test predictions (green=correct, red=wrong)",font=_font(19),fill="white")
    for i,p in enumerate(paths):
        x,y=(i%cols)*cell,54+(i//cols)*(cell+lab); ok=true[i]==pred[i]
        t=Image.open(p).convert("RGB"); t.thumbnail((cell-8,cell-8))
        im.paste(t,(x+4+(cell-8-t.width)//2,y+4+(cell-8-t.height)//2))
        d.rectangle([x+2,y+2,x+cell-3,y+cell-3],outline=(46,204,113) if ok else (231,76,60),width=4)
        d.text((x+6,y+cell+2),f"true: {SHORT[labels[true[i]]]}",font=_font(13),fill=(200,215,230))
        d.text((x+6,y+cell+20),f"pred: {SHORT[labels[pred[i]]]} {conf[i]:.2f}",font=_font(13),
               fill=(46,204,113) if ok else (255,120,100))
    im.save(out); return out
def confusion_image(m,labels,out,title="Confusion matrix - real test set"):
    C=len(labels); cell,left,top=130,190,80
    im=Image.new("RGB",(left+C*cell+20,top+C*cell+60),(13,20,32)); d=ImageDraw.Draw(im)
    d.text((14,14),title,font=_font(19),fill="white"); d.text((14,42),"rows=true, cols=predicted",font=_font(13),fill=(180,195,215))
    mx=max(1,max(max(r) for r in m))
    for i in range(C):
        d.text((10,top+i*cell+52),SHORT.get(labels[i],labels[i]),font=_font(13),fill="white")
        d.text((left+i*cell+8,top+C*cell+10),SHORT.get(labels[i],labels[i]),font=_font(12),fill="white")
        for j in range(C):
            v=m[i][j]; k=v/mx
            col=(int(20+30*k),int(45+150*k),int(70+120*k)) if i==j else (int(45+170*k),50,55)
            d.rectangle([left+j*cell+3,top+i*cell+3,left+(j+1)*cell-3,top+(i+1)*cell-3],fill=col)
            d.text((left+j*cell+52,top+i*cell+45),str(v),font=_font(34),fill="white")
    im.save(out); return out
