YOLOv8 + SAM reaalajas objektituvastus ja segmentatsioon

See projekt ühendab kaks kaasaegset arvutinägemise mudelit – YOLOv8n ja Segment Anything (SAM ViT‑B) – et teostada reaalajas objektide tuvastust ja täpset segmentatsiooni veebikaamera kaadritel. Süsteem töötab ka CPU‑l, mis võimaldab seda kasutada ka madalama jõudlusega sülearvutitel.

Kasutaja saab vajutada SPACE, et jäädvustada hetkekaader ja käivitada tuvastus + segmentatsioon. Kui tuvastatakse inimene, salvestatakse läbipaistva taustaga PNG-fail.
Funktsionaalsus

    Reaalajas veebikaamera voog (OpenCV)

    Objekti tuvastus YOLOv8n mudeliga

    Täpne segmentatsioon SAM ViT‑B mudeliga, kasutades YOLO piirjoont sisendina

    Maski visualiseerimine ja objektide märgistamine

    Inimeste automaatne eraldamine läbipaistva taustaga PNG-failidena

    SAM mudeli automaatne allalaadimine, kui seda pole olemas

    CPU‑sõbralik töörežiim

Süsteemi arhitektuur
1. Sisendkiht

    Veebikaamera (cv2.VideoCapture)

    Kaadri jäädvustamine kasutaja käsul (SPACE)

2. Tuvastuskiht – YOLOv8n

    Tuvastab objektid kaadris

    Tagastab:

        klassi ID

        usaldusväärsuse

        piirjoone (bounding box)

3. Segmentatsioonikiht – SAM ViT‑B

    Kasutab YOLO piirjoont sisendina (prompt)

    Genereerib täpse binaarse maski

    Maski põhjal eraldatakse objekt taustast

4. Väljundkiht

    Maski visualiseerimine

    Piirjoonte ja siltide kuvamine

    Inimese segmentatsiooni salvestamine PNG-failina

Kasutatud mudelid
YOLOv8n

    Väike ja kiire objekti tuvastusmudel

    Sobib hästi CPU‑l töötamiseks

    Fail: yolov8n.pt

SAM ViT‑B

    Universaalne segmentatsioonimudel Meta AI poolt

    Kasutab Vision Transformer arhitektuuri

    Fail: sam_vit_b_01ec64.pth

    Laaditakse automaatselt, kui puudub

Kasutamine

    Käivita programm

    Aken “Webcam” kuvab reaalajas videovoogu

    Vajuta:

        SPACE – käivita YOLO + SAM hetkelisel kaadril

        Q – lõpeta programm

    Kui tuvastatakse inimene, salvestatakse fail 
    
Litsents

Projekt kasutab YOLOv8 ja SAM mudelite litsentse vastavalt nende autoritele (Ultralytics, Meta AI). Kood ise on vabalt kasutatav ja muudetav.
