# Example images

Select a thumbnail on the home page, then choose **Analyze image**. You can also use **Choose image** and select one of these files. Unfake reads the original file, even though the gallery shows a small preview.

| File | Source label | Origin |
| --- | --- | --- |
| photo-chelsea.png | Photo | [Chelsea the cat](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea), Stefan van der Walt, CC0 via scikit-image |
| photo-astronaut.png | Photo | [Eileen Collins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), NASA, public domain via scikit-image |
| ai-moon-rider.png | AI-generated | [Astronaut riding a horse](https://commons.wikimedia.org/wiki/File:A_depiction_of_an_astronaut_riding_a_horse_2022-08-28.png), Asanagi, Stable Diffusion, CC0 |
| ai-space-cat.jpg | AI-generated subject | [Space cat](https://commons.wikimedia.org/wiki/File:Space_cat_2023-07-09.jpg), Asanagi, Stable Diffusion, CC0 |

The labels describe the source, independent of the prediction. Try Chelsea and the astronaut on horseback first. The NASA portrait and space cat illustrate how the center crop can mislead the model. These examples are for demonstrations and do not measure accuracy.

For additional examples, put JPG, PNG or WebP images in `examples/local/` and refresh the page. They appear as **Unverified** because their origins are unspecified. Anyone with access to this running app can view its examples. For a private check, use **Choose image** without copying the file here.
