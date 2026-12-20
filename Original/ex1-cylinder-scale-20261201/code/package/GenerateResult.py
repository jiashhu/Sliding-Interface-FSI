from ngsolve import *
import ngsolve
import numpy as np
def DistributeSol(resDiri,arrays_to_distribute):

    # 即将数值结果分配到若干变量中
    # Assuming resDiri.FV().NumPy() is an ndarray
    data = resDiri.FV().NumPy()
    # Initialize variables to keep track of the current index in data
    current_index = 0

    # Distribute elements into arrays using a loop
    for array in arrays_to_distribute:
        # Calculate the end index for the current array
        end_index = current_index + len(array.vec.FV().NumPy())
        # Use slicing to distribute elements from data into the current array
        array.vec.data = BaseVector(data[current_index:end_index])
        # Update the current index for the next array
        current_index = end_index
def Get_File_List(file_path):
    '''
        output: list of file name, ranked by created time
    '''
    dir_list = os.listdir(file_path)
    if not dir_list:
        print('File path is empty!!')
        return None
    else:
        dir_list = sorted(dir_list, key=lambda x: os.path.getctime(os.path.join(file_path,x)))
        return dir_list
def PVD_Generate(pvd_path,folder_path_set:list,pvd_name,T_end_set:list=[np.inf]):
    '''
        file strcture:
        - pvd_path (single path for pvd file)
            - folder1 (for series of vtk files)
            - folder2
            ...

        the subfolders contain data from different period, and folder_path_set collects all these paths.

        If there are several subfolders, choose vtus in each one according to T_end, and collect in the pvd file. 
        In the folder, time infomation is included in Rel_Mapping.npy (dictionary: vtu_name: time)
    '''
    assert len(T_end_set) == len(folder_path_set)
    T_begin = 0
    pvd_file_list_begin = [
            '<?xml version="1.0"?>',
            '<VTKFile type="Collection" version="0.1"',
            '    byte_order="LittleEndian"',
            '    compressor="vtkZLibDataCompressor">',
            '<Collection>']
    pvd_file_list_content = []
    for vtu_folder_rel_path, T_end in zip(folder_path_set,T_end_set):
        abs_path = os.path.join(pvd_path,vtu_folder_rel_path)
        # to match time steps with vtk number, save this pair in pvd file
        try:
            Map_Data = np.load(os.path.join(abs_path,'Rel_Mapping.npy'),allow_pickle=True).item()
            time_set = np.array(list(Map_Data.values()))
            vtu_name = list(Map_Data.keys())
        except:
            # Arrange vtu files in alphabetical order by file name
            print('No Mapping data!')
            vtu_name = [fname.split('.')[0] for fname in Get_File_List(abs_path) if fname.endswith('vtu')]
            time_set = np.array(list(range(len(vtu_name))))
        # find the index of time steps in the range (default time_set increases)
        index = (time_set>=T_begin) & (time_set<T_end)
        time_period = time_set[index]
        vtu_period = [v_i for v_i, b_v in zip(vtu_name,index) if b_v == True]
        T_begin = T_end

        for vtk_file, t_vtk in zip(vtu_period,time_period):
            mystr1 = '    <DataSet timestep="{}" group="" part="0"'.format(t_vtk)
            mystr2 = '            file="{}.vtu"/>'.format(os.path.join(vtu_folder_rel_path,vtk_file))
            pvd_file_list_content.append(mystr1)
            pvd_file_list_content.append(mystr2)
            
    pvd_file_list_end = [
            '</Collection>',
            '</VTKFile>'
        ]    
    pvd_file_all = pvd_file_list_begin + pvd_file_list_content + pvd_file_list_end
    with open(os.path.join(pvd_path,pvd_name), 'w') as f:
        for single_line in pvd_file_all:
            f.write(single_line + '\n')

class Vtk_out:
    def __init__(self, T_set_old, n_set, pathname, T_begin=0):
        '''
            Generate to be saved Tsets
        '''
        T_set = [T_i for T_i in T_set_old if T_i>T_begin]
        n_set = [n_set[ii] for ii in range(len(n_set)) if T_set_old[ii]>T_begin]
        if len(T_set)==1:
            self.Tsets = np.linspace(T_begin,T_set[0],n_set[0]+1)
        else:
            self.Tsets = np.zeros(1)
            for ii in range(len(T_set)):
                if ii == 0:
                    init,endt = T_begin,T_set[0]
                else:
                    init,endt = T_set[ii-1],T_set[ii]
                self.Tsets = np.append(self.Tsets,np.linspace(init,endt,n_set[ii]+1)[1:])

        self.index = 0
        self.fillnum = len(str(max(n_set)))
        self.pathname = pathname
        self.done = False
        if not os.path.exists(pathname):
            os.makedirs(pathname)
            mystr = '  vtk files are saved in {}  '.format(pathname)
            print('{:#^60}'.format(mystr))
        else:
            self.done = True
        self.Rel_Mapping = {}
    
    def Output(self, mesh, function, tnow, command='', names=['sol'],subdivision=0):
        perform = False
        if command == 'do':
            perform = True
        elif tnow >= self.Tsets[self.index]:
            perform = True
        if perform:
            vtk = VTKOutput(ma=mesh,coefs=function,names=names,\
                            filename=os.path.join(self.pathname,('{}'.format(self.index)).zfill(self.fillnum)),\
                            subdivision=subdivision,legacy=False)
            vtk.Do(time = tnow)
            self.index += 1
        return perform

    def Generate_PVD(self,pvd_name):
        # generate only one path
        PVD_Generate(pvd_path=self.pathname,folder_path_set=[''], pvd_name=pvd_name)