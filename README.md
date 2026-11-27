# KittyNet : simple attention based CNN for counterfactual experiements
 
This project's model is based on [MCS-Net](https://github.com/mengw/MCS-Net), [CAL](https://github.com/raoyongming/CAL), and [WS-DAN](https://github.com/tau-yihouxiang/WS_DAN)
 
The perturbation generation part is my own and explained in the related paper (link will be added later)
The weights still need to be uploaded, so the attention feature is not usable rigth now (except if you train your own model)
 
set-up:
1. download this repo
2. download pandora18k from http://imag.pub.ro/pandora/pandora_download.html (you can also use your own painting images if you'd like)
3. install the requirements
how to use:
 
to visualize attention maps use 
 
```python visual.py path/to/painting.jpg```
 
to visualize a perturbation
 
```python visual.py path/to/painting.jpg --perturb [type]```
 
the 12 type of perturbations are: blur, noise, jpeg, desaturate, hue, contrast, gamma_dark, gamma_bright, warp, shuffle, transfer_runnerup, transfer_random 
 
additional parameters include:
 
```--strenght``` from 0 to 10 (default 5)
 
```--region``` selects the region (based on the clean painting's attention map): most, least, random, random2, matched (default most)
 
```--save``` downloads the image as a png instead of opening it in browser through PIL
