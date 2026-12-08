# Who_that

Face and place recognition for image metadata generation on EPFL archival images from the Culturage Heritage & Innovation Center (CHC).

## Face recognition - Done
Goal: Identify people on EPFL images

Using [InsightFace](https://www.insightface.ai), an open-source tool-kit for facial analysis.

1. face detection
2. face embedding
3. embedding clustering (K-means type)

Finally individual faces (each cluster) are labeled manually by users through a web app.

## Place identification - Work in Progress
Goal: Identify EPFL buildings on images

Using [DINOv3](https://ai.meta.com/research/dinov3/), a vision foundation model, places are embedded and then assigned to a building class.

* References : embeddings of the refs images are averaged to represent embedding of the class
* Queries : image is assigned to closest (similarity wise) class embedding

TO DO: Fine Tuning on selected EPFL building images. 

## Face vs Place

Both tasks are similar, but places are a finite, known set whereas faces are numerous and not always known. These differences influence our implemented solution.
