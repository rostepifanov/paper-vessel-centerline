import cv2
import json
import numpy as np
import nibabel as nib
import voxelmentations as V

from torch.utils.data import Dataset

from aaa.utils import io
from aaa.geometry.misc import reshape, respace

class AMOSLIDCIDataset_(Dataset):
    def __init__(self, datapath, names, *, channels, shape=(64, 64, 64)):
        self.channels = channels

        self.keys = names

        self.shape = shape
        self.shapes = list()

        self.imgs = {}
        self.masks = {}
        self.points = {}

        self.spacings = {}

        for name in names:
            if len(name) == 4:
                imgpath = datapath / 'amos' / 'imgs' / (name + '.nii.gz')
                maskpath = datapath / 'amos' / 'masks' / (name + '.nii.gz')
                poitnspath = datapath / 'amos' / 'knots' / (name + '.json')

                image_ = nib.load(imgpath)
                image = image_.dataobj[:]

                mask = nib.load(maskpath)
                mask = mask.dataobj[:]

            else:
                imgpath = datapath / 'lidc' / 'imgs' / ( '1.3.6.1.4.1.14519.5.2.1.6279.6001.' + name + '.nii.gz')
                maskpath = datapath / 'lidc' / 'masks' / ( '1.3.6.1.4.1.14519.5.2.1.6279.6001.' + name + '.npy.gz')

                poitnspath = datapath / 'lidc' / 'knots' / ( '1.3.6.1.4.1.14519.5.2.1.6279.6001.' +  name + '.json')

                image_ = nib.load(imgpath)
                image = image_.dataobj[:]

                import gzip

                with gzip.GzipFile(maskpath, 'r') as f:
                    mask = np.load(f).astype(np.uint8)
 
            SIZE = image.shape[0]
            HHSIZE = image.shape[0] // 4
            H4SIZE = image.shape[0] // 8

            image = image[H4SIZE:SIZE-H4SIZE, H4SIZE:SIZE-H4SIZE,:]
            mask = mask[H4SIZE:SIZE-H4SIZE, H4SIZE:SIZE-H4SIZE,:]

            spacing = np.absolute(image_.affine.diagonal())[:-1]
            nspacing = (2, 2, 2)
            nshape = np.array(image.shape) * spacing / nspacing

            rshape = ( 2 * np.array(image.shape) * spacing / nspacing ) // 3
            # rshape = (96, 96, 96)

            rspacing = np.array(image.shape) * spacing / rshape

            self.spacings[name] = nspacing

            image = reshape(image, image.shape, rshape, cv2.INTER_LINEAR)

            if len(name) == 4:
                pass
            else:
                image = image[:, ::-1]
            
            self.imgs[name] = image

            if len(name) == 4:
                mask = (mask == 8).astype(np.uint8)
            else:
                mask = np.transpose(mask, (1, 0, 2))
                mask = mask[:, ::-1]

            mask = reshape(mask, mask.shape, nshape, cv2.INTER_NEAREST)
            self.masks[name] = mask

            with open(poitnspath) as f:
                points = np.array(json.load(f)['knots'])

                points[:, 0] = np.clip(points[:, 0], a_min=H4SIZE, a_max=SIZE-H4SIZE-1)
                points[:, 1] = np.clip(points[:, 1], a_min=H4SIZE, a_max=SIZE-H4SIZE-1)

                points = points - np.array([H4SIZE, H4SIZE, 0])

            points = points * np.array(spacing) / np.array(nspacing)
            
            if len(name) == 4:
                pass
            else:
                points[:, [0, 1]] = points[:, [1, 0]]
                points[:, 1] = mask.shape[1] - points[:, 1]

            self.points[name] = points

            self.shapes.append(self.imgs[name].shape)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        key, selector = idx
        nselector = (slice(0, None), slice(0, None), slice(0, None))
        idx = (key, nselector)

        voxel = self.imgs[key][nselector]
        voxel = voxel[:, :, :, None]

        if self.channels:
            voxel = io.split_images(voxel, self.channels)

        voxel = np.moveaxis(voxel, -1, 0)

        mask = self.masks[key][nselector]
        points = self.points[key]

        return voxel, mask, points, key, selector

class AMOSLIDCIMSDatasetAUG2_(Dataset):
    def __init__(self, datapath, names, *, channels, shape=(64, 64, 64), kimimaro=False):
        self.kimimaro = kimimaro
        self.channels = channels

        self.keys = names

        self.shape = shape
        self.shapes = list()

        self.imgs = {}
        self.masks = {}
        self.points = {}

        self.spacings = {}

        for name in names:
            print(name)            

            if len(name) == 4:
                imgpath = datapath / 'amos' / 'imgs' / (name + '.nii.gz')
                maskpath = datapath / 'amos' / 'masks' / (name + '.nii.gz')
                poitnspath = datapath / 'amos' / 'knots' / (name + '.json')

                image_ = nib.load(imgpath)
                image = image_.dataobj[:]

                mask = nib.load(maskpath)
                mask = mask.dataobj[:]

            else:
                imgpath = datapath / 'lidc' / 'imgs' / ( '1.3.6.1.4.1.14519.5.2.1.6279.6001.' + name + '.nii.gz')
                maskpath = datapath / 'lidc' / 'masks' / ( '1.3.6.1.4.1.14519.5.2.1.6279.6001.' + name + '.npy.gz')

                poitnspath = datapath / 'lidc' / 'knots' / ( '1.3.6.1.4.1.14519.5.2.1.6279.6001.' +  name + '.json')

                image_ = nib.load(imgpath)
                image = image_.dataobj[:]

                import gzip

                with gzip.GzipFile(maskpath, 'r') as f:
                    mask = np.load(f).astype(np.uint8)

            SIZE = image.shape[0]
            HHSIZE = image.shape[0] // 4

            image = image[HHSIZE:SIZE-HHSIZE,HHSIZE:SIZE-HHSIZE,:]
            mask = mask[HHSIZE:SIZE-HHSIZE,HHSIZE:SIZE-HHSIZE,:]

            with open(poitnspath) as f:
                points = np.array(json.load(f)['knots'])

                points[:, 0] = np.clip(points[:, 0], a_min=HHSIZE, a_max=SIZE-HHSIZE-1)
                points[:, 1] = np.clip(points[:, 1], a_min=HHSIZE, a_max=SIZE-HHSIZE-1)

                points = points - np.array([HHSIZE, HHSIZE, 0])
    
            spacing = np.absolute(image_.affine.diagonal())[:-1]
            nspacing = np.array((2, 2, 2))

            rshape = ( 2 * np.array(image.shape) * spacing / nspacing ) // 3
            rspacing = np.array(image.shape) * spacing / rshape

            self.spacings[name] = rspacing

            image = reshape(image, image.shape, rshape, cv2.INTER_LINEAR)

            if len(name) == 4:
                pass
            else:
                image = image[:, ::-1]
            
            self.imgs[name] = image

            mask = reshape(mask, mask.shape, rshape, cv2.INTER_NEAREST)

            if len(name) == 4:
                mask = (mask == 8).astype(np.uint8)
            else:
                mask = np.transpose(mask, (1, 0, 2))
                mask = mask[:, ::-1]

            self.masks[name] = mask

            points = points * np.array(spacing) / np.array(rspacing)
            
            if len(name) == 4:
                pass
            else:
                points[:, [0, 1]] = points[:, [1, 0]]
                points[:, 1] = mask.shape[1] - points[:, 1]

            true_points = points
            
            import vtk

            subdivision = 3
            points = vtk.vtkPoints()
            
            for point in true_points:
                points.InsertNextPoint(point)

            polydata = vtk.vtkPolyData()
            polydata.SetPoints(points)
        
            subpoints = vtk.vtkPoints()
        
            for idx in range(polydata.GetNumberOfPoints()):
                point = polydata.GetPoint(idx)
                subpoints.InsertNextPoint(point)
        
            lines = vtk.vtkCellArray()
            lines.InsertNextCell(subpoints.GetNumberOfPoints())
        
            for idx in range(polydata.GetNumberOfPoints()):
                lines.InsertCellPoint(idx)
        
            ctr_polyData = vtk.vtkPolyData()
            ctr_polyData.SetPoints(subpoints)
            ctr_polyData.SetLines(lines)
        
            s = vtk.vtkParametricSpline()
            s.SetPoints(subpoints)
        
            functionSource = vtk.vtkParametricFunctionSource()
            functionSource.SetParametricFunction(s)
            functionSource.SetUResolution(subdivision * subpoints.GetNumberOfPoints())
            functionSource.Update()
            
            from vtk.util.numpy_support  import vtk_to_numpy
            pp = functionSource.GetOutput().GetPoints()
            points = np.array([ (pp.GetPoint(idx)) for idx in range(pp.GetNumberOfPoints()) ])
            
            self.points[name] = np.concatenate([points, np.ones((points.shape[0], 1))], axis=-1)

            self.shapes.append(self.imgs[name].shape)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        key, selector = idx

        nselector = (slice(0, None), slice(0, None), slice(0, None))
        idx = (key, nselector)

        voxel = self.imgs[key][nselector]
        voxel = voxel[:, :, :, None]

        voxel = np.moveaxis(voxel, -1, 0)

        mask = self.masks[key][nselector]
        points = self.points[key]

        aug = V.Sequential([
            V.GaussNoise(variance=0.1, p=0.1),
            V.GaussBlur(p=0.2),
            V.IntensityShift(shift_limit=0.1, p=1.),
            V.AxialPlaneAffine(
                angle_limit=52,
                scale_limit=0.05,
                shift_limit=0.1,
                p=1.0,
                fill_value=-1000
            ),
        ])

        voxel = np.moveaxis(voxel, 0, -1)
        auged = aug(voxel=voxel, mask=mask, points=points)

        voxel, mask, points = auged['voxel'], auged['mask'], auged['points'][:, :3]

        if self.channels:
            voxel = io.split_images(voxel, self.channels)

        voxel = np.moveaxis(voxel, -1, 0)

        return voxel, mask, points, key, selector

