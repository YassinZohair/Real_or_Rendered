# Demo images

The fixed images the demo app offers as examples and `demo/run_demo_set.py` scores: 5 real photos and 5 AI-generated
images of matching scenes (sunsets, beaches, the sea, a garden, a café table), so the subject gives nothing away.

- `real_whatsapp_*.jpg`: photos taken with a phone camera.
- `ai_whatsapp_*.jpg`: images made with current text-to-image tools, none of which are in our training data.

Every image was sent through WhatsApp and saved back, so all ten carry real sharing damage (WhatsApp resized,
recompressed and stripped their metadata). They are kept byte for byte as received: two real photos are stored
sideways, and rotating them would re-save the JPEG and change the compression traces the detectors read.

After changing this folder, run `python demo/run_demo_set.py` again before recording the demo, and
`python demo/run_demo_set.py --check` before the live demo.
