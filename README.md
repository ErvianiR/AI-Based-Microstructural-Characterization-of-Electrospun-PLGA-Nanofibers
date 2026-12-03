# AI-Based-Microstructural-Characterization-of-Electrospun-PLGA-Nanofibers
Deep learning-based SEM image segmentation and microstructural characterization of electrospun PLGA nanofibers using U-net and computer vision.


Python | Deep-Learning | Computer-Vision | U-Net | Image Segmentation | SEM Image Analysis | Biomaterials



**1. Project Overview**

A Python-based computer vision and deep learning project for automated microstructural characterization of electrospun Poly(lactic-co-glycolic acid) (PLGA) nanofibers using Scanning Electron Microscopy (SEM) images.

The workflow combines image preprocessing, classical image segmentation, and a U-Net deep learning model to identify nanofiber structures and extract quantitative microstructural properties. U-Net segmentation is evaluated against traditional Otsu thresholding, while AI-derived measurements are compared with reference-mask-based characterization.


**2. Dataset**

Source: Hotaling et al. (2015), Dataset for the validation and use of DiameterJ an open source nanofiber diameter measurement tool. (Data Folder 4)
Original images: 12 PLGA SEM images (6 monodisperse and 6 bimodal).
Reference_mask : 12 masks (6 monodisperse and 6 bimodal)
Mask convention: White pixels represent fibers and black pixels represent background and pores.

(https://doi.org/10.1016/j.dib.2015.07.012)

The dataset is not included in this repository.
Please obtain the original data from the published source and follow its applicable usage and redistribution terms.


**3. Main Features**

   1. SEM image inspection and preprocessing.
   2. Image and reference-mask pairing.
   3. Patch extraction and dataset preparation.
   4. U-Net-based nanofiber segmentation.
   5. Classical segmentation using Otsu thresholding.
   6. Quantitative microstructural characterization.
   7. Segmentation evaluation using Dice, IoU, precision, recall, and F1-score.
   8. AI prediction versus reference-mask characterization comparison.
   9. Statistical analysis and visualization.

   **_Dataset split:_**
         
   - Training: 8 original images.
         
   - Validation: 2 original images.
         
   - Testing: 2 original images.


**4. Preliminary Results**

U-Net and Otsu segmentation were evaluated on 30 test patches originating from two original SEM images.

   - Dise => U-Net (0.9523) ; Otsu (0.9395)
   - IoU  => U-Net (0.9092) ; Otsu (0.8873)
   - Precision  => U-Net (0.9546) ; Otsu (0.9029)
   - Recall  => U-Net (0.9512) ; Otsu (0.9826)
   - F1-Score  => U-Net (0.9523) ; Otsu (0.9395)

U-Net achieved higher Dice, IoU, precision, and F1-score, while Otsu achieved higher recall.

These results are preliminary because the test patches originate from only two original SEM images. They should not be interpreted as evidence of generalization to a larger or independent dataset.


**5. Tools and Technology**

   - Programming: Python

   - Deep Learning: PyTorch

   - Image Processing: OpenCV, scikit-image, tifffile

   - Data Analysis: NumPy, Pandas, Scikit-learn

   - Visualization: Matplotlib, Seaborn

   - Image Format: TIFF


**6. Project Structure**

Biomaterial_Scaffold/

├── data/

│   ├── download_instruction.md

├── scr/

│   ├── config.py

│   ├── 01_inspect_data.py

│   ├── 02_pair_dataset.py

│   ├── 03_preprocessing.py

│   ├── 04_segmentation.py

│   ├── 05_prepare_dataset.py

│   ├── 06_unet_model.py

│   ├── 07_train_model.py

│   ├── 08_evaluate_model.py

│   ├── 09_unet_characterization.py

│   ├── 10_reference_characterization.py

│   ├── 11_ai_ref_comparison.py

│   ├── 12_statistical_analysis.py

│   └── 13_visualization.py

├── models/

├── outputs/

└── README.md


**7. Limitations**

1) The dataset contains only 12 original SEM images.
2) Test performance is based on 30 patches from two original images, not an independent large-scale dataset.
3) Diameter measurements are image-based estimates reported in pixels because physical pixel-size calibration is unavailable.
4) Statistical agreement results are preliminary due to the limited number of test images.
5) The model has not been validated on other biomaterials or industrial quality-control applications.


**8. Dataset Reference**

Hotaling, N. A., Bharti, K., Kriel, H., & Simon, C. G., Jr. (2015). Dataset for the validation and use of DiameterJ an open source nanofiber diameter measurement tool. Data in Brief, 5, 13–22.

* Original SEM images and reference masks are attributed to the dataset reference. The image-processing workflow, U-Net implementation, and downstream analyses were developed for this project.

