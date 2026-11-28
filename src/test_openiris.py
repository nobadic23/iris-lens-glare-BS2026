import cv2, iris

def encode(path, eye_side):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    out = pipeline.estimate(iris.IRImage(img_data=img, image_id=path, eye_side=eye_side))
    if out["error"]:
        print("GREŠKA", path, out["error"])
        return None
    return out["iris_template"]

pipeline = iris.IRISPipeline()
matcher = iris.HammingDistanceMatcher()

a = encode("data/CASIA-Iris-Interval/001/L/S1001L01.jpg", "left")
b = encode("data/CASIA-Iris-Interval/001/L/S1001L02.jpg", "left")
c = encode("data/CASIA-Iris-Interval/002/L/S1002L01.jpg", "left")

if a and b and c:
    print("ista osoba:   ", matcher.run(a, b))
    print("druga osoba:  ", matcher.run(a, c))