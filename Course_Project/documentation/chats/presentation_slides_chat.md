# Chat log: building and formatting the presentation slides

This is a record of my conversation with Claude Code (Anthropic) while I made the course presentation in Figma Slides for *JSCC with Unequal Error Protection over OFDM*. 

Deck: Figma Slides file "DIP-Slides".
Tools used: Claude Code with the Figma MCP connector, and the Python scripts in this repo to generate result figures.

---

## 1. Initial deck

> **Me:** here is a link for the figma slides, i need you to make a presentation about the project here First i need a few slides on Error correction and Compresseion (source and channel coding) along with a few examples of algos used there (5-6 slides easily Shannon capacity and Joint Source Channel Coding and some past work explanation then slides on what i did, it needs to be intuitive, present my results and also give the algo and the link to the website and the codebase so that i can give a live demo. also i need to tell them what other methods are there

> **Me:** I have connected figma

**Assistant:** Read `README.md`, `documentation/report.md`, the metrics CSVs in `results/metrics/`, and the figures in `results/`. It then built the deck in Figma:
- Foundations: the communication pipeline, Huffman coding, known compression algorithms, channel coding, known error-correcting codes, and why compressed streams are fragile.
- Shannon and JSCC: channel capacity, the separation theorem, the "cliff" simulation, the joint-coding idea, a timeline of past work, and the families of JSCC.
- My method: the channel models, bit priorities, the pipeline, the optimiser, and a worked Lena example.
- Results: grayscale SNR sweep, visual comparisons, ablation, multispectral/RGB, and a comparison with other methods.
- Live demo (website and GitHub links), wrap-up, and Q&A. Speaker notes were added to every slide.

## 2. Hamming code as a Venn diagram

> **Me:** on slide 7, introduce Hamming as the venn diagram thingy

> **Me:** in this i need the venn diagram represntation instead of the worked out example

> **Me:** I just need d1 d2 d3 d4 p1 p2 p3, thats all nothing else in the circles no decode no nothin g

**Assistant:** Replaced the worked Hamming(7,4) example with a three-circle Venn diagram (p₁, p₂, p₃). Then simplified it so the circles contain only the labels d₁–d₄ and p₁–p₃.


## 3. Chart readability on a projector

> **Me:** slide 24 i need a way to discriminate the images well as projector is not that good

> **Me:** blue and green are looking the same

**Assistant:** Made each line on the PSNR chart distinct with different markers, dash styles and thicker strokes. Recoloured water-filling from blue to purple so it no longer looks like the green JSCC-UEP line.

## 4. Showing both channels

> **Me:** 24 onwards, can you mention both the channels

> **Me:** i want them on different slides

**Assistant:** Added Case B (distance attenuation) results next to Case A (urban multipath). Then split the chart and image slides into separate Case A and Case B slides, and renumbered the deck.

## 5. Images for every image type and the allocation math

> **Me:** ok i need images of all three, bw, colored and multi spectral, also while telling our method add one slide explainging how we got the bit priorities and how is it allocating the rates and all (like in 2-3 slides, the math should be clear)

**Assistant:**
- Generated colour-Lena comparisons for both channels with `scripts/evaluate_custom.py`, because `peppers_color.png` turned out to be greyscale.
- Added slides on the rate-distortion optimiser: tier sensitivity ΔDᵢ, sub-carrier failure probability, and the Lagrangian rate allocation. The numbers came from running the project code (`src/jscc/rd_optimizer.py`, `spiht.py`, `fec.py`).

## 6. Less math

> **Me:** too amth heavy, follow 18 from 17, 20 21 22 i need to be condensed in 2 slides and not math heavy

**Assistant:** Replaced the equation slides with two intuitive slides: "How we measure which bits matter" and "How the rates are allocated". The old slides were hidden, not deleted.

> **Me:** to measure bit priorites i need the math but not that detailed and also use a diff font for math

**Assistant:** Added one short formula per step on the bit-priority slide. The equations were typeset as vector graphics in a LaTeX-style (Computer Modern) font using matplotlib.

## 7. Font sizes and formatting

> **Me:** do not use small fonts i will not be visible on th eprojectore

**Assistant:** Raised every text on the visible slides to at least 24 px. Then fixed the overlaps and wrapping this caused on about a dozen slides.

> **Me:** slide 18 i need the text bigger and spaced out

> **Me:** slide 19 also make the font bigger and slides 25 to 30 format them properly

**Assistant:**
- Enlarged and re-spaced slides 18 and 19.
- Rebuilt the six image-comparison slides (grayscale, colour and multispectral, each on Case A and Case B) in one consistent layout: five large image tiles, the method name and PSNR under each, and a one-line takeaway.

## 8. Consistent SNR on the grayscale slides

> **Me:** greysclae lena are two cases in two diff snrs why? give same snr to both

> **Me:** anything but 0 and 4

**Assistant:** Regenerated both grayscale Lena comparisons at 2 dB with the same script. Updated the numbers, and added a note that the multi-image average at 2 dB favours water-filling.

## 9. QR code for the live demo

> **Me:** for the last thing, can you make a qr code of the website and put it in the 35th slide?

**Assistant:** Generated a QR code for the project website with the `segno` Python library and placed it on a white tile inside the "Interactive website" card on slide 35, the live-demo slide. Made the URL text slightly smaller and shortened the description to make room. Added a reminder to the speaker notes to let the audience scan the code before the demo.

> **Me:** https://harsh070105.github.io/Digital_Image_Processing/ this si the website link

**Assistant:** Confirmed that the QR code already points to exactly this URL, which was taken from the README, and suggested scanning it once with a phone before the presentation.

